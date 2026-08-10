from dotenv import load_dotenv
from openai import OpenAI
from test_embeddings import similarity
from pdf_reader import extract_text_from_pdf
from test_skill_match import get_embedding
import json


load_dotenv()
client = OpenAI()


def get_Job_Skills_array(job_description):
    response1 = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": 'You are an experienced HR manager. Return only a JSON array of strings of the technical skills. No markdown. No explanation. Example: ["Python", "Docker"]',
            },
            {
                "role": "user",
                "content": f"Read this job description and extract the required technical skills. Include programming languages and libraries. Return only a JSON array of strings.\n\n{job_description}",
            },
        ],
    )
    answer1 = response1.choices[0].message.content
    return answer1


def get_CV_skills_array(cv_text):
    response2 = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": 'You are an experienced HR manager. Return only a JSON array of strings of the technical skills. No markdown. No explanation. Example: ["Python", "Docker"]',
            },
            {
                "role": "user",
                "content": f"Read this CV and extract the technical skills. Return only a JSON array of strings.\n\n{cv_text}",
            },
        ],
    )
    answer2 = response2.choices[0].message.content
    return answer2


if __name__ == "__main__":
    job_description = """
Junior AI Engineer - Computer Vision
Required: Python, PyTorch or TensorFlow, OpenCV, Computer Vision, Docker, MLOps, YOLO
"""

    cv_text = extract_text_from_pdf("cv.pdf")

    job_answer = get_Job_Skills_array(job_description)
    cv_answer = get_CV_skills_array(cv_text)

    job_skills = json.loads(job_answer)
    cv_skills = json.loads(cv_answer)

    print("JOB:", job_skills)
    print("CV:", cv_skills)

    cv_embeddings = []
    for skill in cv_skills:
        cv_embeddings.append(get_embedding(skill))

    matched = []
    missing = []

    for job_skill in job_skills:
        job_emb = get_embedding(job_skill)
        best_score = 0

        for cv_emb in cv_embeddings:
            score = similarity(job_emb, cv_emb)
            if score > best_score:
                best_score = score

        if best_score >= 0.50:
            matched.append(job_skill)
        else:
            missing.append(job_skill)

    match_score = int((len(matched) / len(job_skills)) * 100)
    print("Matched:", matched)
    print("Missing:", missing)
    print("Score:", match_score)
