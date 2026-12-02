# Full flow - learn this in order

## Tools map
| Need | Tool in this project | File |
|---|---|---|
| Frontend (Python) | Streamlit | frontend/app.py |
| Connecting API | requests -> FastAPI (HTTP + JSON) | frontend/api_client.py, backend/main.py |
| Backend (Python) | FastAPI + Uvicorn | backend/main.py |
| Validation | Pydantic | backend/schemas.py |
| Database (relational) | PostgreSQL + SQLAlchemy | backend/database.py, models.py |
| LLM | Groq (openai/gpt-oss-120b) | backend/groq_service.py |
| LangChain | prompt | llm | parser chain | backend/rag_service.py |
| Embeddings | local MiniLM model (text -> numbers) | backend/rag_service.py |
| Vector DB | ChromaDB (saved in backend/chroma_db) | backend/rag_service.py |
| RAG | retrieve top 4 records, then LLM answers | backend/rag_service.py |

## Flow A: Extract and Save (LLM)
1. User types text in Streamlit -> "Process with AI".
2. api_client.process_summary() -> POST /api/process-summary.
3. Pydantic validates (not empty, max 5000).
4. groq_service builds a system prompt (with today's date) -> Groq -> JSON.
5. Output is cleaned (age 0-120, valid date, empty -> null).
6. Streamlit fills the form. User edits. "Save Patient".
7. POST /api/patients -> Pydantic -> SQLAlchemy -> PostgreSQL row.
8. Same patient is also embedded and stored in ChromaDB (step for RAG).

## Flow B: Ask AI (RAG)
1. User asks "Which patients had fever?" -> POST /api/ask.
2. Question -> embedding (vector).
3. ChromaDB finds the 4 most similar patient records (similarity search).
4. LangChain prompt = rules + found records + question.
5. Groq LLM answers ONLY from those records.
6. Answer + record names shown in Streamlit.

## Why RAG?
The LLM does not know your database. RAG fetches the right records first, then the LLM answers from them. This reduces made-up answers.

## Practice exercises
1. Save 5 fictional patients, then ask: "who has bronchitis", "what was advised to Neha".
2. Open /docs and call POST /api/ask directly.
3. Delete backend/chroma_db, click Rebuild index, ask again (vector DB rebuilt from PostgreSQL).
4. Change TOP_K in rag_service.py from 4 to 1 and see how answers change.
5. Edit the PROMPT in rag_service.py and observe the behavior.

## Flow C: Voice (new)
Mic (st.audio_input) -> WAV bytes -> api_client.transcribe -> POST /api/transcribe (multipart) -> Groq Whisper -> text -> summary box -> Flow A.

## Flow D: Explain (new)
Patient card -> POST /api/patients/{id}/explain -> record read from PostgreSQL -> Groq LLM rewrites in English/Tamil/Hindi using only record facts.
