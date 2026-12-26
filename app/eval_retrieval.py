
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


ROOT = Path(__file__).resolve().parents[1]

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

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
)

chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

store = InMemoryVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
)

# Known facts taken from our project documentation.
# Markers are diagnostic anchors, not full relevance labels.
test_cases = [
    {
        "question": "Why did the project use QLoRA?",
        "marker": "makes adaptation practical",
    },
    {
        "question": "What was the trained verifier's macro-F1?",
        "marker": "0.8292",
    },
    {
        "question": "What was the verifier's unsupported recall?",
        "marker": "73.13%",
    },
    {
        "question": "How many optimizer steps did QLoRA training use?",
        "marker": "516 optimizer steps",
    },
]

for test in test_cases:
    results = store.similarity_search_with_score(
        query=test["question"],
        k=len(chunks),
    )

    matching_ranks = [
        rank
        for rank, (doc, _) in enumerate(results, start=1)
        if test["marker"].lower() in doc.page_content.lower()
    ]

    print(f"\nQuestion: {test['question']}")
    print(f"Known fact: {test['marker']}")
    print(f"Matching ranks: {matching_ranks}")

    for k in (3, 6):
        found = any(rank <= k for rank in matching_ranks)
        print(f"  Evidence marker found at k={k}: {found}")
