from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SummaryRequest(BaseModel):
    summary: str = Field(..., min_length=1, max_length=5000)

    @field_validator("summary", mode="before")
    @classmethod
    def strip_summary(cls, v):
        return v.strip() if isinstance(v, str) else v


class PatientBase(BaseModel):
    patient_name: str = Field(..., min_length=1, max_length=100)
    age: Optional[int] = Field(None, ge=0, le=120)
    visit_date: Optional[date] = None
    diagnosis: Optional[str] = Field(None, max_length=2000)
    symptoms: Optional[str] = Field(None, max_length=2000)
    medication: Optional[str] = Field(None, max_length=2000)
    doctors_advice: Optional[str] = Field(None, max_length=2000)

    @field_validator("patient_name", mode="before")
    @classmethod
    def strip_name(cls, v):
        return v.strip() if isinstance(v, str) else v

    @field_validator("diagnosis", "symptoms", "medication", "doctors_advice", mode="before")
    @classmethod
    def blank_to_none(cls, v):
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v


class PatientCreate(PatientBase):
    pass


class PatientOut(PatientBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime


class ExtractedData(BaseModel):
    """Result of AI extraction. Every field may be null."""

    patient_name: Optional[str] = None
    age: Optional[int] = None
    visit_date: Optional[date] = None
    diagnosis: Optional[str] = None
    symptoms: Optional[str] = None
    medication: Optional[str] = None
    doctors_advice: Optional[str] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, v):
        return v.strip() if isinstance(v, str) else v


class SourceOut(BaseModel):
    patient_id: Optional[int] = None
    patient_name: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut] = []


class TranscribeResponse(BaseModel):
    text: str


class ExplainRequest(BaseModel):
    language: Literal["English", "Tamil", "Hindi"] = "English"


class ExplainResponse(BaseModel):
    explanation: str
