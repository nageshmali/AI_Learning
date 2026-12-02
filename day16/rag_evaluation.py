# Load the knowledge base
documents = {}

with open("knowledge_base.txt","r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        doc_id, text = line.split(":",1)
        documents[doc_id.strip()] = text.strip()
print("Loaded documents:", len(documents))


#################################################3##

# golden dataset
golden_dataset = {
    "question": "How many days can employees work from home, and is approval required?",

    "ground_truth": (
        "Employees can work from home for 2 days per week. "
        "Manager approval is required."
    ),

    "relevant_doc_ids": ["DOC1", "DOC2"]
}


#########################################################
# simulated rag output

# In a real project, these IDs come from Qdrant retrieval.
retrieved_doc_ids = ["DOC1", "DOC3"]

# In a real project, this comes from the LLM.
generated_answer = (
    "Employees can work from home for 2 days per week. "
    "Manager approval is not required."
)
print("\nRetrieved Context:")

for doc_id in retrieved_doc_ids:
    print(doc_id, ":", documents[doc_id])

print("\nGenerated Answer:")
print(generated_answer)

###########################################################

# Context precision
relevant_retrieved = sum(
    doc_id in golden_dataset["relevant_doc_ids"]
    for doc_id in retrieved_doc_ids
)

context_precision = relevant_retrieved / len(retrieved_doc_ids)

########################################################

# CONTEXT RECALL

total_relevant = len(golden_dataset["relevant_doc_ids"])

context_recall = relevant_retrieved / total_relevant

#########################################################
# FAITHFULNESS

# These judgments are manually provided for this demo.
answer_claims = [
    {"claim": "WFH is allowed for 2 days.", "supported": True},
    {"claim": "Manager approval is not required.", "supported": False}
]

supported_claims = sum(
    claim["supported"] for claim in answer_claims
)

faithfulness = supported_claims / len(answer_claims)

############################################################
# FINAL EVALUATION REPORT


print("\n========== RAG EVALUATION ==========")

print(f"Context Precision:  {context_precision:.2f}")
print(f"Context Recall:     {context_recall:.2f}")
print(f"Faithfulness:       {faithfulness:.2f}")