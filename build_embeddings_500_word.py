from sentence_transformers import SentenceTransformer
import pickle

# Load document
with open("docs/fz_TN_Insurance.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Chunk text
chunk_size = 500
chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

# Load lightweight embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = model.encode(chunks, show_progress_bar=True)

# Save to disk
with open("embeddings.pkl", "wb") as f:
    pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)

print("Embeddings created and saved successfully.")
