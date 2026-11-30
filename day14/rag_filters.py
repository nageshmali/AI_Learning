import os
import json
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams, Filter, FieldCondition, MatchValue, PayloadSchemaType

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY or not GROQ_API_KEY:
    raise ValueError("Missing API keys in .env")

###################################################################

# CONNECT TO QDRANT
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
print("Connected to Qdrant Cloud!")

# CREATE COLLECTION
COLLECTION_NAME = "knowledgeJSON"
EMBEDDING_SIZE = 384

# delete existing
if qdrant_client.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    qdrant_client.delete_collection(COLLECTION_NAME)

# create new collection with cosine distance
qdrant_client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE
    )
)
print(f"Created collection: {COLLECTION_NAME}")

#########################################################################

# load knowledge from json
with open("knowledge.json","r", encoding="utf-8") as f:
    documents = json.load(f)

if not isinstance(documents, list) or not documents:
    raise ValueError("knowledge.json must contain a non-empty JSON list")

required_keys = {"department", "topic", "text"}

for i, document in enumerate(documents):

    if not isinstance(document,dict):
        raise ValueError(f"Document {i} must be a JSON object")

    if not required_keys.issubset(document.keys()):
        raise ValueError(f"Document {i} is missing required keys")

    if not all(
        isinstance(document[key], str) and document[key].strip()
        for key in required_keys
    ):
        raise ValueError(f"Document {i} contains invalid or empty values")

print(f"Loaded {len(documents)} documents")

##########################################################################

# load embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model ready!")

# generate embeddings
texts = [document["text"] for document in documents]
embeddings = embedding_model.encode(texts)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")

#######################################################################

# create qdrant points
points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id = i + 1,
        vector=embedding.tolist(),
        payload={
            "department" : documents[i]["department"],
            "topic" : documents[i]["topic"],
            "text" : documents[i]["text"]
        }
    )

    points.append(point)

######################################################################

# upload documents to qdrant
qdrant_client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True
)

print(f"Uploaded {len(points)} documents!")

######################################################################

# create payload indexes

qdrant_client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="department",
    field_schema=PayloadSchemaType.KEYWORD,
    wait=True
)

qdrant_client.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="topic",
    field_schema=PayloadSchemaType.KEYWORD,
    wait=True
)
print("Payload indexes created for department and topic!")

#####################################################################

# retrieval from qdrant using filter

def search(query, user_department, top_k = 3):
    # Convert user query into embedding
    query_vector = embedding_model.encode(query).tolist()

    # create metadata filter
    query_filter = Filter(
        must=[
            FieldCondition(
                key="department",
                match = MatchValue(value=user_department)
            )
        ]
    )

    # Search Qdrant using vector similarity and metadata filter
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    ).points

    return results

##################################################################

# test search
question = "How many days employee can work from home?"

results = search(query=question, user_department="HR", top_k=3)

print("\nRetrieved Documents:\n")
for result in results:
    print(f"Score: {result.score:.3f}")
    print(f"Department: {result.payload['department']}")
    print(f"Topic: {result.payload['topic']}")
    print(f"Text: {result.payload['text']}")
    print()

#####################################################################

# INITIALIZE GROQ CLIENT

groq_client = Groq(api_key=GROQ_API_KEY)

groq_model = "qwen/qwen3.8-27b"

def generate_answer(question, results):
    if not results:
        return "I couldn't find any relevant information in the knowledge base."

    context = ""

    for i,result in enumerate(results, start=1):
        context += f"""
                Document {i}:
                Department:{result.payload['department']}
                Topic: {result.payload['topic']}
                Information: {result.payload['text']}
                """

    system_prompt = """
                    You are a helpful company knowledge assistant.

                    Answer the user's question using only the information provided in the context.

                    If the context does not contain the answer, say:
                    "I don't have enough information to answer that question."

                    Do not make up information.
                    """

    user_prompt = f"""
                    Context:
                    {context}

                    Question:
                    {question}

                    Answer:
                    """

    response = groq_client.chat.completions.create(
        model=groq_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


################################################################################

# TEST COMPLETE RAG PIPELINE

question = "How many days can employees work from home?"

# Step 1: Retrieve relevant documents from Qdrant
results = search(
    query=question,
    user_department="HR",
    top_k=3
)

# Step 2: Generate answer using retrieved documents
answer = generate_answer(question, results)

print("\n========== RAG ANSWER ==========\n")
print(answer)
        

