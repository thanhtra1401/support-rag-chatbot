from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

embedding = model.encode(
    "pin điện thoại tụt nhanh"
)

print(len(embedding))