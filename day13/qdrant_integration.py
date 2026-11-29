# IMPORT

import os
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# get the env variables from env

load_dotenv()
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# connect to qdrant
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

print("Connected to Qdrant Cloud")


# create qdrant collection

COLLECTION_NAME = "knowledgeBase"
EMBEDDING_SIZE = 384

# delete collection if already exists
if qdrant_client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    qdrant_client.delete_collection(COLLECTION_NAME)

# create collection
qdrant_client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE,
    ),
)

print(f"Created collection: {COLLECTION_NAME}")
print(f"Vector size: {EMBEDDING_SIZE}")
print("Distance: COSINE")


# Load our knowledge base
with open("knowledge.txt", "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]
# ["line 1 ", "line2", "line3"....]
print(f"Loaded {len(documents)} documents")


# create embeddings
print("Loading embedding model...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model ready!")


embeddings = embedding_model.encode(documents)
print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")


# create qdrant points
points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id=i + 1, vector=embedding.tolist(), payload={"text": documents[i]}
    )

    points.append(point)


# upload to qdrant

qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)

print(f"Uploaded {len(points)} documents to Qdrant!")


# retrieval from qdrant


def search(query, top_k=3):

    # convert query to embedding
    query_vector = embedding_model.encode(query)

    # search in qdrant for similar vector
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    ).points

    return results


# test search
query = "How many days employee work from office?"

results = search(query, top_k=3)

print("\nSearch results: \n")
for result in results:
    print(f"Score: {result.score:.3f}")
    print(result.payload["text"])
    print()


# connecto to groq
groq_client = Groq(api_key=GROQ_API_KEY)


# ask the llm
def ask_llm(question, context):
    prompt = f"""
            Answer the question using only the information provided below.

            Context:{context}
            Question:{question}

            If the answer is not present in the context, say:
            "I don't know based on the provided information."
            """

    message = {"role": "user", "content": prompt}

    messages = [message]

    response = groq_client.chat.completions.create(
        model="qwen/qwen3.8-27b", messages=messages
    )

    return response.choices[0].message.content


# call the functions and complete rag pipeline
question = "How many days employee work from office?"

results = search(question, top_k=3)

# extract the context from retrive result
context = "\n".join(result.payload["text"] for result in results)

answer = ask_llm(question, context)

print("\nFinal Answer:")
print(answer)
