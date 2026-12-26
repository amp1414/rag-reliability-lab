
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


ROOT = Path(__file__).resolve().parents[1]

# 1. Load our project documents
files = [
    ROOT / "README.md",
    ROOT / "docs" / "REPRODUCIBILITY.md",
]

documents = [
    Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={"source": str(path.relative_to(ROOT))},
    )
    for path in files
]

# 2. Split documents into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
)

chunks = splitter.split_documents(documents)

# 3. Initialize a local embedding model (CPU)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

# 4. Create an in-memory vector store
vector_store = InMemoryVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
)

# 5. Search for relevant evidence
question = "Why did this project use QLoRA?"

results = vector_store.similarity_search_with_score(
    query=question,
    k=5,
)

print(f"Total chunks indexed: {len(chunks)}")
print(f"Question: {question}\n")

for rank, (doc, score) in enumerate(results, start=1):
    print(f"\nResult {rank}")
    print(f"Score: {score:.4f}")
    print(f"Source: {doc.metadata['source']}")
    print(doc.page_content)
    print("-" * 60)


# Diagnostic: locate the known relevant README passage
all_results = vector_store.similarity_search_with_score(
    query=question,
    k=len(chunks),
)

for rank, (doc, score) in enumerate(all_results, start=1):
    if "Why QLoRA?" in doc.page_content:
        print("\n--- Known relevant passage ---")
        print(f"Rank: {rank} out of {len(chunks)}")
        print(f"Similarity: {score:.4f}")
        print(f"Source: {doc.metadata['source']}")
        print(doc.page_content)
        break