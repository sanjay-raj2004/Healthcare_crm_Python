from datetime import date

import streamlit as st

import api_client
from api_client import ApiError

st.set_page_config(page_title="Healthcare CRM", page_icon="🏥", layout="wide")

# ---------- Session state defaults (widget keys) ----------
FORM_DEFAULTS = {
    "summary": "",
    "patient_name": "",
    "patient_age": None,
    "visit_date": None,
    "diagnosis": "",
    "symptoms": "",
    "medication": "",
    "doctors_advice": "",
}
for _key, _value in FORM_DEFAULTS.items():
    st.session_state.setdefault(_key, _value)

st.session_state.setdefault("process_msg", None)   # (kind, text)
st.session_state.setdefault("save_msg", None)      # (kind, text)
st.session_state.setdefault("records_error", None)
st.session_state.setdefault("patients", [])
st.session_state.setdefault("patients_loaded", False)
st.session_state.setdefault("question", "")
st.session_state.setdefault("ask_result", None)
st.session_state.setdefault("ask_msg", None)
st.session_state.setdefault("voice_msg", None)
st.session_state.setdefault("explanations", {})

LANG_CODES = {"Auto": None, "English": "en", "Tamil": "ta", "Hindi": "hi"}


# ---------- Helpers ----------
def show_message(msg):
    if not msg:
        return
    kind, text = msg
    if kind == "success":
        st.success(text)
    else:
        st.error(text)


def clean_text(value, limit=2000):
    if value is None:
        return ""
    return str(value).strip()[:limit]


def load_patients():
    try:
        st.session_state.patients = api_client.get_patients()
        st.session_state.records_error = None
        st.session_state.patients_loaded = True
    except ApiError as exc:
        st.session_state.records_error = str(exc)
        st.session_state.patients_loaded = False


# ---------- Callbacks ----------
def on_process_click():
    st.session_state.process_msg = None
    st.session_state.save_msg = None

    summary = (st.session_state.summary or "").strip()
    if not summary:
        st.session_state.process_msg = (
            "error",
            "Please type or paste a patient summary first.",
        )
        return

    try:
        result = api_client.process_summary(summary)
    except ApiError as exc:
        st.session_state.process_msg = ("error", str(exc))
        return

    st.session_state.patient_name = clean_text(result.get("patient_name"), 100)

    age = result.get("age")
    if isinstance(age, int) and not isinstance(age, bool) and 0 <= age <= 120:
        st.session_state.patient_age = age
    else:
        st.session_state.patient_age = None

    visit = result.get("visit_date")
    try:
        st.session_state.visit_date = date.fromisoformat(visit) if visit else None
    except (TypeError, ValueError):
        st.session_state.visit_date = None

    st.session_state.diagnosis = clean_text(result.get("diagnosis"))
    st.session_state.symptoms = clean_text(result.get("symptoms"))
    st.session_state.medication = clean_text(result.get("medication"))
    st.session_state.doctors_advice = clean_text(result.get("doctors_advice"))

    st.session_state.process_msg = (
        "success",
        "Done! Please review the fields below, edit if needed, then click Save Patient.",
    )


def on_save_click():
    st.session_state.save_msg = None
    st.session_state.process_msg = None

    name = (st.session_state.patient_name or "").strip()
    if not name:
        st.session_state.save_msg = ("error", "Patient Name is required.")
        return

    age = st.session_state.patient_age
    if age is not None and not (0 <= age <= 120):
        st.session_state.save_msg = ("error", "Age must be between 0 and 120.")
        return

    visit = st.session_state.visit_date
    payload = {
        "patient_name": name,
        "age": int(age) if age is not None else None,
        "visit_date": visit.isoformat() if visit else None,
        "diagnosis": clean_text(st.session_state.diagnosis) or None,
        "symptoms": clean_text(st.session_state.symptoms) or None,
        "medication": clean_text(st.session_state.medication) or None,
        "doctors_advice": clean_text(st.session_state.doctors_advice) or None,
    }

    try:
        api_client.save_patient(payload)
    except ApiError as exc:
        st.session_state.save_msg = ("error", str(exc))
        return

    # Clear the form and refresh the records
    for key, value in FORM_DEFAULTS.items():
        st.session_state[key] = value
    load_patients()
    st.session_state.save_msg = ("success", f"Patient '{name}' saved successfully.")


def on_ask_click():
    st.session_state.ask_msg = None
    st.session_state.ask_result = None
    question = (st.session_state.question or "").strip()
    if not question:
        st.session_state.ask_msg = ("error", "Please type a question first.")
        return
    try:
        st.session_state.ask_result = api_client.ask_question(question)
    except ApiError as exc:
        st.session_state.ask_msg = ("error", str(exc))


def on_reindex_click():
    st.session_state.ask_msg = None
    try:
        result = api_client.reindex()
        st.session_state.ask_msg = ("success", f"Index rebuilt: {result.get('indexed', 0)} patient(s).")
    except ApiError as exc:
        st.session_state.ask_msg = ("error", str(exc))


def on_transcribe_click():
    st.session_state.voice_msg = None
    audio = st.session_state.get("voice_audio")
    if audio is None:
        st.session_state.voice_msg = ("error", "Please record your voice first.")
        return
    try:
        text = api_client.transcribe(
            audio.getvalue(), "recording.wav", LANG_CODES.get(st.session_state.voice_lang)
        )
    except ApiError as exc:
        st.session_state.voice_msg = ("error", str(exc))
        return
    existing = (st.session_state.summary or "").strip()
    st.session_state.summary = f"{existing} {text}".strip()[:5000]
    st.session_state.voice_msg = (
        "success",
        "Voice converted to text. Check the summary, then click Process with AI.",
    )


def on_explain_click(patient_id):
    language = st.session_state.get(f"lang_{patient_id}", "English")
    try:
        text = api_client.explain_patient(patient_id, language)
        st.session_state.explanations[patient_id] = ("success", text)
    except ApiError as exc:
        st.session_state.explanations[patient_id] = ("error", str(exc))


# ---------- Page ----------
st.title("🏥 Healthcare CRM")
st.caption(
    "Use fictional patient data only. The summary text is sent to the Groq API for processing."
)

# Patient summary
st.subheader("Patient Summary")
if hasattr(st, "audio_input"):
    st.audio_input("🎙️ Record the visit by voice (optional)", key="voice_audio")
    lang_col, btn_col = st.columns([1, 2])
    with lang_col:
        st.selectbox("Speech language", list(LANG_CODES), key="voice_lang")
    with btn_col:
        st.write("")
        st.button("Convert voice to text", on_click=on_transcribe_click)
    show_message(st.session_state.voice_msg)
else:
    st.warning("Voice recording needs Streamlit 1.40 or newer. Run: pip install -U streamlit")
st.text_area(
    "Describe the patient visit in plain language",
    key="summary",
    height=140,
    max_chars=5000,
    placeholder="Example: Today patient Neha Har, age 19, visited the hospital. "
    "She was diagnosed with fever and headache. The doctor prescribed medication "
    "and advised her to take rest.",
)
st.button("Process with AI", type="primary", on_click=on_process_click)
show_message(st.session_state.process_msg)

# Form fields
st.subheader("Patient Details")
col_name, col_age, col_date = st.columns(3)
with col_name:
    st.text_input("Patient Name", key="patient_name", max_chars=100)
with col_age:
    st.number_input(
        "Patient Age",
        min_value=0,
        max_value=120,
        value=None,
        step=1,
        format="%d",
        key="patient_age",
    )
with col_date:
    st.date_input("Visit Date", value=None, format="YYYY-MM-DD", key="visit_date")

st.text_area("Diagnosis", key="diagnosis", height=80, max_chars=2000)
st.text_area("Symptoms", key="symptoms", height=80, max_chars=2000)
st.text_area("Medication", key="medication", height=80, max_chars=2000)
st.text_area("Doctor's Advice", key="doctors_advice", height=80, max_chars=2000)

st.button("Save Patient", type="primary", on_click=on_save_click)
show_message(st.session_state.save_msg)

# Patient records
st.divider()
head_col, refresh_col = st.columns([5, 1])
with head_col:
    st.subheader("Patient Records")
with refresh_col:
    st.button("Refresh", on_click=load_patients)

if not st.session_state.patients_loaded:
    load_patients()

if st.session_state.records_error:
    st.error(st.session_state.records_error)
elif not st.session_state.patients:
    st.info("No patient records yet.")
else:
    columns = st.columns(3)
    for index, patient in enumerate(st.session_state.patients):
        with columns[index % 3]:
            with st.container(border=True):
                st.markdown(f"#### {patient.get('patient_name', 'Unknown')}")
                age = patient.get("age")
                st.write(f"**Age:** {age if age is not None else '—'}")
                st.write(f"**Visit date:** {patient.get('visit_date') or '—'}")
                st.write(f"**Diagnosis:** {patient.get('diagnosis') or '—'}")
                st.write(f"**Symptoms:** {patient.get('symptoms') or '—'}")
                st.write(f"**Medication:** {patient.get('medication') or '—'}")
                st.write(f"**Doctor's advice:** {patient.get('doctors_advice') or '—'}")
                pid = patient.get("id")
                with st.expander("Explain in simple language"):
                    st.selectbox("Language", ["English", "Tamil", "Hindi"], key=f"lang_{pid}")
                    st.button("Explain", key=f"explain_{pid}", on_click=on_explain_click, args=(pid,))
                    saved = st.session_state.explanations.get(pid)
                    if saved:
                        if saved[0] == "success":
                            st.info(saved[1])
                        else:
                            st.error(saved[1])


# Ask AI (RAG)
st.divider()
st.subheader("Ask AI about patient records")
st.caption("RAG: your question is searched in the vector database (ChromaDB), then the LLM answers from the matching records.")
st.text_input(
    "Your question",
    key="question",
    max_chars=1000,
    placeholder="Example: Which patients had fever? What was advised for Neha?",
)
ask_col, idx_col = st.columns([1, 1])
with ask_col:
    st.button("Ask AI", type="primary", on_click=on_ask_click)
with idx_col:
    st.button("Rebuild index", on_click=on_reindex_click)
show_message(st.session_state.ask_msg)
result = st.session_state.ask_result
if result:
    st.info(result.get("answer", ""))
    names = [s.get("patient_name") for s in result.get("sources", []) if s.get("patient_name")]
    if names:
        st.caption("Records used: " + ", ".join(names))
