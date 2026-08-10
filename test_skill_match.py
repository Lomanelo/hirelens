from dotenv import load_dotenv
from openai import OpenAI
from test_embeddings import similarity

load_dotenv()
client = OpenAI()


def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


if __name__ == "__main__":
    job_skills = ["Python", "Docker", "Computer Vision", "PyTorch"]
    cv_skills = ["Python", "Firebase", "Git", "Figma"]

    cv_embeddings = []
    for skill in cv_skills:
        emb = get_embedding(skill)
        cv_embeddings.append(emb)

    matched = []
    missing = []

    for job_skill in job_skills:
        job_emb = get_embedding(job_skill)
        best_score = 0

        for cv_emb in cv_embeddings:
            score = similarity(job_emb, cv_emb)
            if score > best_score:
                best_score = score

        print(job_skill, "best score:", best_score)

        if best_score >= 0.50:
            matched.append(job_skill)
        else:
            missing.append(job_skill)

    print("Matched:", matched)
    print("Missing:", missing)
