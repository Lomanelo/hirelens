from pdf_reader import extract_text_from_pdf
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()


cvText = extract_text_from_pdf("cv.pdf")

response = client.chat.completions.create(
    model = "gpt-4o-mini",
    messages=[
        {"role":"system", "content" : "You are an experienced HR manager. You will be given a job description or a CV and should reply with a list of the required skills when its a job description or the person's technical skills when its a CV."},{
            "role":"user", "content": f"Read this {cvText}, if it's a job description ; Extract the required technical skills, Return them as a simple list. If it's a CV ; Extract the person's technical skills, Return them as a simple list"
        }

    ]
)

answer = response.choices[0].message.content

print(answer)