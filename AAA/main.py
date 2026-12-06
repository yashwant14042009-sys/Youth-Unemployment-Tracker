"""FastAPI Backend Server for Youth Unemployment Analyzer & Career Support System.

Integrates 7 Custom-Trained AI Models + Database + Analytics.
"""

from __future__ import annotations

import csv
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent


def _load_local_env() -> None:
    """Read simple KEY=VALUE settings without overriding host environment."""
    env_file = BASE_DIR / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_load_local_env()

import analytics_charts
import database
import ml_engine
import vision_proctor
from ai_models import AIModelSuite

HTML_FILE = BASE_DIR / "Youth Career Platform — Alvance.html"

app = FastAPI(
    title="Youth Career Platform (YCP) API",
    description="AI/ML-Based Youth Employment Analyzer — classical ML and 8 feature models",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("YCP_CORS_ORIGINS", "").split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(self)")
    return response

# Load all 8 trained AI models at startup
AI = AIModelSuite()


@app.on_event("startup")
def on_startup() -> None:
    database.init_db()
    AI.load_all()
    if AI.is_loaded:
        print("All 8 custom AI models loaded successfully.")
    else:
        print("WARNING: AI models not found — run `python ai_models.py` to train.")


# ═══ Request Schemas ═══

class RegisterReq(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    role: Literal["student", "employer", "mentor"] = "student"
    college_or_company: str = Field(default="", max_length=160)

    @field_validator("email")
    @classmethod
    def validate_email_address(cls, value: str) -> str:
        value = value.strip().lower()
        pattern = r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
        local, _, domain = value.rpartition("@")
        if (len(value) > 254 or len(local) > 64 or not re.fullmatch(pattern, value)
                or ".." in local or any(len(label) > 63 for label in domain.split("."))):
            raise ValueError("Enter a valid email address, such as name@example.com")
        return value


class LoginReq(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email_address(cls, value: str) -> str:
        return RegisterReq.validate_email_address(value)


class ReadinessReq(BaseModel):
    tech_skill_ratio: float
    verified_ratio: float
    mock_interview_score: float
    soft_skill_score: float
    projects_count: int
    portfolio_score: float
    course_progress: float


class ResumeNLPReq(BaseModel):
    resume_text: str = Field(min_length=1, max_length=30000)
    required_skills: list[str] = Field(max_length=80)
    role_name: str = Field(min_length=1, max_length=120)


class NLPAnalysisReq(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    comparison_text: str = Field(default="", max_length=12000)
    required_skills: list[str] = Field(default_factory=list, max_length=80)


class InterviewEvalReq(BaseModel):
    question: str
    answer: str
    keywords: list[str] = []
    expected_exact: str = ""
    reference_answer: str = ""


class JobCreateReq(BaseModel):
    company: str
    role: str
    job_type: str = "Job"
    location: str = "Remote"
    deadline: str = "2026-11-25"
    skills: list[str]
    salary_lpa: float = 6.0


class GazeReq(BaseModel):
    user_id: str = "guest"
    session_type: str = "interview"
    image_b64: str


class GazeFeatureReq(BaseModel):
    face_cx: float
    face_cy: float
    face_w: float
    face_h: float
    yaw_offset: float
    pitch_offset: float
    face_present: float


class JobMatchReq(BaseModel):
    skill_overlap: float
    verified_overlap: float
    project_relevance: float
    tfidf_similarity: float
    readiness_norm: float


class TTSReq(BaseModel):
    text: str


class STTReq(BaseModel):
    text: str  # Demo only: audio is not accepted by this endpoint.


class UserAppStateReq(BaseModel):
    state: dict[str, Any]

    @field_validator("state")
    @classmethod
    def validate_state_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            size = len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Profile state must contain JSON data") from exc
        if size > 250_000:
            raise ValueError("Profile data is too large to save")
        return value


# ═══ Core Endpoints ═══

@app.get("/")
def serve_home() -> FileResponse:
    if not HTML_FILE.exists():
        raise HTTPException(status_code=404, detail="Frontend HTML not found")
    return FileResponse(
        HTML_FILE,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"},
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "ai_models_loaded": AI.is_loaded,
        "legacy_ml_metrics": ml_engine.ENGINE.metrics,
        "custom_ai_metrics": AI.all_metrics() if AI.is_loaded else {},
    }


# ═══ Auth Endpoints ═══

@app.post("/api/auth/register")
def register(req: RegisterReq) -> dict[str, Any]:
    uid = "u_" + uuid.uuid4().hex[:10]
    pw_hash = database.hash_password(req.password)
    with database.get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE lower(email) = lower(?)", (req.email,)).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="Email already registered")
        conn.execute(
            "INSERT INTO users (id, name, email, password_hash, role, college_or_company) VALUES (?, ?, ?, ?, ?, ?)",
            (uid, req.name, req.email, pw_hash, req.role, req.college_or_company),
        )
        conn.execute(
            """INSERT OR IGNORE INTO student_profiles
               (user_id, target_role, dream_company, skills_json)
               VALUES (?, '', '', '[]')""",
            (uid,),
        )
        conn.commit()
    token = database.create_session(uid)
    return {"id": uid, "name": req.name, "email": req.email, "role": req.role,
            "college": req.college_or_company, "token": token}


@app.post("/api/auth/login")
def login(req: LoginReq) -> dict[str, Any]:
    with database.get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, role, college_or_company, password_hash FROM users WHERE lower(email) = lower(?)",
            (req.email,),
        ).fetchone()
        if not row or not database.verify_password(req.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password")
        if not row["password_hash"].startswith("pbkdf2_sha256$"):
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (database.hash_password(req.password), row["id"]),
            )
            conn.commit()
        result = {key: row[key] for key in ("id", "name", "email", "role", "college_or_company")}
    result["token"] = database.create_session(result["id"])
    return result


def _session_user_id(authorization: str | None) -> tuple[str, str]:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Please log in again to access your profile")
    user_id = database.get_session_user(token.strip())
    if not user_id:
        raise HTTPException(status_code=401, detail="Your session expired. Please log in again")
    return user_id, token.strip()


@app.get("/api/profile/me")
def get_my_profile(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user_id, _ = _session_user_id(authorization)
    return {"state": database.get_user_app_state(user_id)}


@app.put("/api/profile/me")
def save_my_profile(
    req: UserAppStateReq,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    user_id, _ = _session_user_id(authorization)
    database.save_user_app_state(user_id, req.state)
    return {"saved": True}


@app.post("/api/auth/logout")
def logout(authorization: str | None = Header(default=None)) -> dict[str, bool]:
    _, token = _session_user_id(authorization)
    database.revoke_session(token)
    return {"logged_out": True}


# ═══ Jobs & Courses ═══

@app.get("/api/jobs")
def get_jobs() -> list[dict[str, Any]]:
    return database.list_jobs()


@app.post("/api/jobs")
def create_job(req: JobCreateReq) -> dict[str, Any]:
    job = {
        "job_id": "c_" + uuid.uuid4().hex[:8],
        "company": req.company,
        "role": req.role,
        "job_type": req.job_type,
        "location": req.location,
        "deadline": req.deadline,
        "skills": req.skills,
        "salary_lpa": req.salary_lpa,
    }
    return database.add_job(job)


@app.get("/api/courses")
def get_courses() -> list[dict[str, Any]]:
    with database.get_conn() as conn:
        rows = conn.execute("SELECT * FROM courses").fetchall()
    return [dict(r) for r in rows]


@app.get("/api/candidates")
def get_candidates() -> list[dict[str, Any]]:
    with (BASE_DIR / "data" / "candidates_dataset.csv").open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))[:20]


# ═══ CUSTOM AI MODEL ENDPOINTS ═══

# --- Model 1: ReadinessNeuralNet (Regression) ---
@app.post("/api/ai/readiness")
def ai_readiness(req: ReadinessReq) -> dict[str, Any]:
    if not AI.is_loaded:
        return ml_engine.ENGINE.predict_readiness(req.model_dump())
    return AI.readiness.predict(req.model_dump())


# --- Model 2: PlacementClassifierNet (Binary Classification) ---
@app.post("/api/ai/placement")
def ai_placement(req: ReadinessReq) -> dict[str, Any]:
    if not AI.is_loaded:
        return {"error": "Models not trained"}
    return AI.placement.predict(req.model_dump())


# --- Model 3: JobMatchRankerNet (Dual-Head Neural Ranker) ---
@app.post("/api/ai/job-match")
def ai_job_match(req: JobMatchReq) -> dict[str, Any]:
    if not AI.is_loaded:
        return {"error": "Models not trained"}
    return AI.job_match.predict(req.model_dump())


# --- Model 4: InterviewNLPModel (TF-IDF + NN Answer Evaluator) ---
@app.post("/api/ai/evaluate-answer")
def ai_evaluate_answer(req: InterviewEvalReq) -> dict[str, Any]:
    if not AI.is_loaded:
        return ml_engine.ENGINE.evaluate_interview_answer(req.question, req.answer, req.keywords, req.expected_exact)
    result = AI.interview.evaluate(req.question, req.answer, req.keywords)
    result["answer_accuracy"] = AI.interview_accuracy.evaluate(
        req.question,
        req.answer,
        req.reference_answer or req.expected_exact,
        req.keywords,
    )
    return result


# --- Model 5: GazeAttentionNet (Camera Gaze Classifier) ---
@app.post("/api/ai/gaze")
def ai_gaze(req: GazeFeatureReq) -> dict[str, Any]:
    if not AI.is_loaded:
        return {"error": "Models not trained"}
    return AI.gaze.predict(req.face_cx, req.face_cy, req.face_w, req.face_h,
                           req.yaw_offset, req.pitch_offset, req.face_present)


# --- Model 6: SpeechRecognizerModel (Custom STT) ---
@app.post("/api/ai/stt")
def ai_stt(req: STTReq) -> dict[str, Any]:
    if not AI.is_loaded:
        return {"error": "Models not trained"}
    result = AI.speech.transcribe_text(req.text)
    result["mode"] = "synthetic_text_demo"
    result["audio_recognition"] = False
    return result


# --- Model 7: TextToSpeechModel (Formant Synthesis TTS) ---
@app.post("/api/ai/tts")
def ai_tts(req: TTSReq) -> dict[str, Any]:
    if not AI.is_loaded:
        return {"error": "Models not trained"}
    return AI.tts.synthesize(req.text)


# --- Combined: Full prediction pipeline ---
@app.post("/api/ai/full-prediction")
def ai_full_prediction(req: ReadinessReq) -> dict[str, Any]:
    features = req.model_dump()
    classical = ml_engine.ENGINE.predict_readiness(features)
    classical["algorithms"] = {
        "readiness": "Ridge Linear Regression",
        "placement": "Logistic Regression",
        "segmentation": "K-Means",
    }
    if not AI.is_loaded:
        return {"classical_ml": classical}
    readiness = AI.readiness.predict(features)
    placement = AI.placement.predict(features)
    return {
        "classical_ml": classical,
        "readiness": readiness,
        "placement": placement,
        "combined_verdict": "Strong Candidate" if readiness["predicted_readiness"] >= 70 and placement["placement_probability"] >= 60 else "Needs Development",
    }


# ═══ Legacy Endpoints (backward compatible) ═══

@app.post("/api/ml/readiness")
def predict_readiness(req: ReadinessReq) -> dict[str, Any]:
    result = ml_engine.ENGINE.predict_readiness(req.model_dump())
    result["algorithms"] = {
        "readiness": "Ridge Linear Regression",
        "placement": "Logistic Regression",
        "segmentation": "K-Means",
    }
    return result


@app.post("/api/nlp/resume")
def analyze_resume(req: ResumeNLPReq) -> dict[str, Any]:
    return ml_engine.ENGINE.analyze_resume_nlp(req.resume_text, req.required_skills, req.role_name)


@app.post("/api/nlp/analyze-text")
def analyze_nlp_text(req: NLPAnalysisReq) -> dict[str, Any]:
    """Show normalized tokens, filtered/stemmed text, n-grams, TF-IDF and skill terms."""
    return ml_engine.NLP_PROCESSOR.analyze_text(req.text, req.comparison_text, req.required_skills)


@app.post("/api/nlp/resume-upload")
async def upload_resume(file: UploadFile = File(...), role_name: str = Form("Software Developer"), required_skills: str = Form("Java,SQL,DSA,Git")) -> dict[str, Any]:
    raw = await file.read()
    text = raw.decode("utf-8", errors="ignore")
    skills_list = [s.strip() for s in required_skills.split(",") if s.strip()]
    analysis = ml_engine.ENGINE.analyze_resume_nlp(text, skills_list, role_name)
    analysis["filename"] = file.filename
    return analysis


@app.post("/api/nlp/evaluate-answer")
def evaluate_answer(req: InterviewEvalReq) -> dict[str, Any]:
    return ai_evaluate_answer(req)


@app.get("/api/analytics/student")
def student_analytics(role: str = "") -> dict[str, Any]:
    return analytics_charts.generate_student_analytics(role)


@app.get("/api/analytics/employer")
def employer_analytics() -> dict[str, Any]:
    return analytics_charts.generate_employer_market_analytics()


@app.post("/api/vision/gaze")
def check_gaze(req: GazeReq) -> dict[str, Any]:
    res = vision_proctor.analyze_frame_base64(req.image_b64)
    if res.get("looking_away"):
        database.log_proctor_event(req.user_id, req.session_type, "looking_away", res.get("reason", ""))
    return res


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=os.getenv("YCP_HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", os.getenv("YCP_PORT", "8001"))),
        reload=False,
    )
