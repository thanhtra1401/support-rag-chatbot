import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="support_docs"
)

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

docs_path = Path("./documents")

for file in docs_path.glob("*.txt"):

    content = file.read_text(
        encoding="utf-8"
    )

    embedding = model.encode(
        content
    ).tolist()

    collection.add(
        ids=[file.stem],
        documents=[content],
        embeddings=[embedding]
    )

    print(f"Added: {file.name}")

print("Database created")