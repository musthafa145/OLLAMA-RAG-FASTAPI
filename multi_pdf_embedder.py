from pathlib import Path
import pickle
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

embedder = SentenceTransformer("all-MiniLM-L6-v2")

all_chunks = []
all_embeddings = []

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def split_into_chunks(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks

for pdf_path in Path("docs").glob("*.pdf"):
    text = extract_text_from_pdf(pdf_path)
    chunks = split_into_chunks(text)

    for chunk in chunks:
        all_chunks.append({
            "text": chunk,
            "source": pdf_path.name
        })

        emb = embedder.encode(chunk)
        all_embeddings.append(emb)

with open("multi_embeddings.pkl", "wb") as f:
    pickle.dump(
        {
            "chunks": all_chunks,
            "embeddings": all_embeddings
        },
        f
    )
