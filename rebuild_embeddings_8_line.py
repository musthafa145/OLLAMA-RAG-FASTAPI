from sentence_transformers import SentenceTransformer
import pickle

# Load document
with open("docs/fz_TN_Insurance.txt", "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f.readlines() if line.strip()]
    
# Section-style chunks (group every 8 lines)
chunks = []
temp = []
for line in lines:
    temp.append(line)
    if len(temp) >= 8:
        chunks.append(" ".join(temp))
        temp = []

if temp:
    chunks.append(" ".join(temp))

print(f"Total chunks created: {len(chunks)}")

# Embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create embeddings
embeddings = model.encode(chunks, show_progress_bar=True)

# Save
with open("embeddings.pkl", "wb") as f:
    pickle.dump({"chunks": chunks, "embeddings": embeddings}, f)

print("Section-based embeddings rebuilt successfully.")
