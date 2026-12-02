"""Talks to the FastAPI backend. Contains no secrets, only the backend address."""

import os

import requests

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

SHORT_TIMEOUT = 15   # seconds, for save and list
AI_TIMEOUT = 60      # seconds, the LLM can be slow


class ApiError(Exception):
    """An error with a message that is safe to show to the user."""


def _extract_error(response):
    """Turn a backend error response into a readable message."""
    try:
        data = response.json()
    except ValueError:
        return f"Backend error (HTTP {response.status_code})."

    detail = data.get("detail") if isinstance(data, dict) else None

    if isinstance(detail, str):
        return detail

    if isinstance(detail, list):  # FastAPI/Pydantic validation errors
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = item.get("loc") or []
                field = str(loc[-1]) if loc else "input"
                parts.append(f"{field}: {item.get('msg', 'invalid value')}")
        if parts:
            return "Invalid input - " + "; ".join(parts)

    return f"Backend error (HTTP {response.status_code})."


def _request(method, path, timeout, **kwargs):
    url = f"{BACKEND_URL}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.exceptions.ConnectionError:
        raise ApiError(
            "Cannot reach the backend server. Make sure it is running "
            f"(expected at {BACKEND_URL}) and try again."
        )
    except requests.exceptions.Timeout:
        raise ApiError("The backend took too long to respond. Please try again.")
    except requests.exceptions.RequestException as exc:
        raise ApiError(f"Unexpected network error: {exc}")

    if not response.ok:
        raise ApiError(_extract_error(response))

    try:
        return response.json()
    except ValueError:
        raise ApiError("The backend returned a response that could not be read.")


def process_summary(summary):
    """Send free text to the backend; returns the extracted fields as a dict."""
    return _request("POST", "/api/process-summary", AI_TIMEOUT, json={"summary": summary})


def save_patient(patient):
    """Save one patient record; returns the saved record (with id and created_at)."""
    return _request("POST", "/api/patients", SHORT_TIMEOUT, json=patient)


def get_patients():
    """Return all saved patients, newest first."""
    return _request("GET", "/api/patients", SHORT_TIMEOUT)


def ask_question(question):
    """RAG question about saved patients; returns {"answer": ..., "sources": [...]}."""
    return _request("POST", "/api/ask", AI_TIMEOUT, json={"question": question})


def reindex():
    """Rebuild the vector index from the database."""
    return _request("POST", "/api/reindex", AI_TIMEOUT)


def transcribe(audio_bytes, filename="recording.wav", language=None):
    """Send a voice recording; returns the transcribed text."""
    data = {"language": language} if language else {}
    files = {"file": (filename, audio_bytes, "audio/wav")}
    return _request("POST", "/api/transcribe", AI_TIMEOUT, files=files, data=data)["text"]


def explain_patient(patient_id, language="English"):
    """Plain-language explanation of one saved record."""
    return _request(
        "POST", f"/api/patients/{patient_id}/explain", AI_TIMEOUT, json={"language": language}
    )["explanation"]
