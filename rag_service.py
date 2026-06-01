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

def retrieve_context(question):

    embedding = model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=2
    )

    docs = results["documents"][0]

    return "\n\n".join(docs)