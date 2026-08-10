from dotenv import load_dotenv
from openai import OpenAI
import numpy as np


def similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    load_dotenv()
    client = OpenAI()

    text1 = "Python"
    text2 = "Built scripts using Python and Numpy"
    text3 = "I like cooking pasta"

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text1
    )
    embedding1 = response.data[0].embedding

    response2 = client.embeddings.create(
        model="text-embedding-3-small",
        input=text2
    )
    embedding2 = response2.data[0].embedding

    response3 = client.embeddings.create(
        model="text-embedding-3-small",
        input=text3
    )
    embedding3 = response3.data[0].embedding

    print(len(embedding1))
    print(embedding1[:5])
    print("Python vs Python experience:", similarity(embedding1, embedding2))
    print("Python vs cooking:", similarity(embedding1, embedding3))
