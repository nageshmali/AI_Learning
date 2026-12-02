from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

knowledge = """Employees receive 24 days of paid leave per year
Employees work from the office on Tuesday, Wednesday and Thursday.
Monday and Friday are optional work-from-home days.
Employees receive Rs 3000 per month for gym reimbursement.
Employees can claim Rs 2000 per month for home internet.
Employees have a 90 day notice period.
"""

# FIXED SIZE
fixed = CharacterTextSplitter(separator="", chunk_size=20, chunk_overlap=0)
for i, chunk in enumerate(fixed.split_text(knowledge),1):
    print("\nChunk\n")
    print(chunk)
    print("-----------------")


# Paragraph SIZE
fixed = CharacterTextSplitter(separator="\n\n", chunk_size=20, chunk_overlap=0)
for i, chunk in enumerate(fixed.split_text(knowledge),1):
    print("\nChunk\n")
    print(chunk)
    print("-----------------")


# Recursive paragrapgh SIZE
recursive = RecursiveCharacterTextSplitter(chunk_size=20, chunk_overlap=20)
for i, chunk in enumerate(recursive.split_text(knowledge),1):
    print("\nChunk\n")
    print(chunk)
    print("-----------------")
