import os
from dotenv import load_dotenv
from pathlib import Path
from groq import Groq
import re

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("API NOT FOUND")

client = Groq(api_key=my_api_key)

model = "qwen/qwen3.8-27b"

knowledge_base = {"age": "Nagesh's age is 24 years", "worth": "he has 20 million"}


def retrieveInfo(query):
    query = query.lower()

    if re.search(r"\bage\b", query):
        return knowledge_base["age"]
    elif re.search(r"\bworth\b", query):
        return knowledge_base["worth"]
    else:
        return None


def ask_llm(question):
    context = retrieveInfo(question)

    system_prompt = {
        "role": "system",
        "content": f"""
    You are an assistant that answers questions using the provided context.

    Context: {context}

    Instructions:
    1. Answer the user's question using the context.
    2. If the context contains the requested information, provide it directly.
    3. If the context is None or does not contain the answer, say
       "I don't have that information."
    4. Do not make up information.
    5. Answer in one line only.
    """,
    }

    message = {"role": "user", "content": question}

    messages = [system_prompt, message]

    response = client.chat.completions.create(model=model, messages=messages)

    ans = response.choices[0].message.content
    return ans


print(ask_llm("how old is Nagesh"))