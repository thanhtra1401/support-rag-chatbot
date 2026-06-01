import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    "support_docs"
)

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

query = "pin điện thoại tụt nhanh"

embedding = model.encode(
    query
).tolist()

results = collection.query(
    query_embeddings=[embedding],
    n_results=2
)

print(results["documents"])