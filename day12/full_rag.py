import os
from groq import Groq
from dotenv import load_dotenv
import numpy as np
from sentence_transformers import SentenceTransformer


load_dotenv()

embeddingModel = SentenceTransformer("all-MiniLM-L6-v2")
groqModel = "qwen/qwen3.8-27b"

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("API key not found")

client = Groq(api_key=my_api_key)


documents = [
    "Employees receive 24 days of paid leave per year.",
   
    "Employees work from the office on Tuesday, Wednesday and Thursday. "
    "Monday and Friday are optional work-from-home days.",
   
    "Employees receive Rs 3000 per month for gym reimbursement.",
   
    "Employees can claim Rs 2000 per month for home internet.",
   
    "Employees have a 90 day notice period."
]

document_embeddings = embeddingModel.encode(documents)



def cosine_similartity(a,b):
    return np.dot(a,b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def get_similar_document(queryEmbedding):
    scores = []
    for i,document in enumerate(document_embeddings):
        score = cosine_similartity(queryEmbedding,document)
        scores.append((score,documents[i]))

    scores.sort(reverse=True)
    return scores[0]


def ask_llm(query,context):
    sys_prompt=f"""Answer only based on this context. do not hallucinate. Context: {context}"""
    system_message={
        "role": "system",
        "content": sys_prompt

    }
    message={
        "role": "user",
        "content": query
    }
    messages=[system_message, message]
    response=client.chat.completions.create(model=groqModel, messages=messages)
    answer=response.choices[0].message.content
    return answer



query = "Which days of the week does an employee has to work from office?"
queryEmbedding = embeddingModel.encode(query)
score,context = get_similar_document(queryEmbedding)


answer = ask_llm(query,context)

print(score)
print(context)
print(answer)