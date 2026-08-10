from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from pdf_reader import extract_text_from_pdf
from skills import get_job_skills, get_cv_skills, get_evidence_and_questions
from embeddings import match_skills
import os


load_dotenv()
app = FastAPI(title="HireLens", description="AI Job Intelligence Engine")

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), job_description: str = Form(...)):
    file_bytes = await file.read()

    with open("temp_cv.pdf", "wb") as f:
        f.write(file_bytes)

    cv_text = extract_text_from_pdf("temp_cv.pdf")

    if len(cv_text) < 50:
        if os.path.exists("temp_cv.pdf"):
            os.remove("temp_cv.pdf")
        return {
            "error": "Could not extract enough text from the PDF. Try a text-based CV."
        }

    job_skills = get_job_skills(job_description)
    cv_skills = get_cv_skills(cv_text)
    matched, missing, match_score = match_skills(job_skills, cv_skills)
    extras = get_evidence_and_questions(cv_text, matched, missing)

    if os.path.exists("temp_cv.pdf"):
        os.remove("temp_cv.pdf")

    return {
        "match_score": match_score,
        "matched_skills": matched,
        "missing_skills": missing,
        "job_skills": job_skills,
        "cv_skills": cv_skills,
        "evidence": extras.get("evidence", []),
        "interview_questions": extras.get("interview_questions", []),
    }
