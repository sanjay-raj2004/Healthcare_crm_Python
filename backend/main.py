from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

import models
import schemas
from database import Base, engine, get_db
from groq_service import GroqServiceError, explain_patient, extract_patient_data, transcribe_audio
import rag_service
from rag_service import RagError


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        Base.metadata.create_all(bind=engine)
        print("Database ready: table 'patients' exists.")
    except SQLAlchemyError as exc:
        # Keep the server alive so /health still works and you can read the error.
        print("WARNING: could not connect to the database.")
        print("Check DATABASE_URL in backend/.env and that PostgreSQL is running.")
        print(f"Details: {exc.__class__.__name__}")
    yield


app = FastAPI(title="Healthcare CRM API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/health/db")
def health_db(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to the database. Check DATABASE_URL in .env and that PostgreSQL is running.",
        )
    return {"status": "ok", "database": "connected"}


@app.post("/api/process-summary", response_model=schemas.ExtractedData)
def process_summary(request: schemas.SummaryRequest):
    try:
        return extract_patient_data(request.summary)
    except GroqServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@app.post("/api/patients", response_model=schemas.PatientOut, status_code=201)
def create_patient(patient: schemas.PatientCreate, db: Session = Depends(get_db)):
    record = models.Patient(**patient.model_dump())
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=503, detail="Could not save the patient. Database error.")
    # Also put the patient into the vector DB (RAG). A failure here must not break saving.
    try:
        rag_service.index_patient(record)
    except Exception as exc:
        print(f"WARNING: patient saved but not indexed for RAG: {exc}")
    return record


@app.get("/api/patients", response_model=List[schemas.PatientOut])
def list_patients(db: Session = Depends(get_db)):
    try:
        stmt = select(models.Patient).order_by(
            models.Patient.created_at.desc(), models.Patient.id.desc()
        )
        return list(db.scalars(stmt).all())
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Could not read patients. Database error.")


@app.get("/api/patients/{patient_id}", response_model=schemas.PatientOut)
def get_patient(patient_id: int, db: Session = Depends(get_db)):
    try:
        record = db.get(models.Patient, patient_id)
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Could not read the patient. Database error.")
    if record is None:
        raise HTTPException(status_code=404, detail="Patient not found")
    return record


@app.post("/api/ask", response_model=schemas.AskResponse)
def ask_question(request: schemas.AskRequest):
    """RAG: search the vector DB, then let the LLM answer from the found records."""
    try:
        return rag_service.ask(request.question)
    except RagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)


@app.post("/api/reindex")
def reindex(db: Session = Depends(get_db)):
    """Rebuild the vector DB from all PostgreSQL rows."""
    try:
        patients = list(db.scalars(select(models.Patient)).all())
        count = rag_service.reindex_all(patients)
    except RagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database error while reading patients.")
    return {"indexed": count}


@app.post("/api/transcribe", response_model=schemas.TranscribeResponse)
async def transcribe(file: UploadFile = File(...), language: Optional[str] = Form(None)):
    """Voice recorder: audio file -> text (Groq Whisper)."""
    audio = await file.read()
    try:
        text = await run_in_threadpool(transcribe_audio, audio, file.filename or "recording.wav", language)
    except GroqServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    return {"text": text}


@app.post("/api/patients/{patient_id}/explain", response_model=schemas.ExplainResponse)
def explain(patient_id: int, request: schemas.ExplainRequest, db: Session = Depends(get_db)):
    """AI tool: explain one record in simple English, Tamil or Hindi."""
    try:
        record = db.get(models.Patient, patient_id)
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Could not read the patient. Database error.")
    if record is None:
        raise HTTPException(status_code=404, detail="Patient not found")
    data = schemas.PatientOut.model_validate(record).model_dump(mode="json")
    try:
        return {"explanation": explain_patient(data, request.language)}
    except GroqServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
