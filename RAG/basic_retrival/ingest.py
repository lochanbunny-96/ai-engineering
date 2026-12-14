from pathlib import Path
import chromadb
from pypdf import PdfReader
from config import *
from embeddings import embed

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    COLLECTION, metadata={"hnsw:space": "cosine"}
)

def load_pdf(path: str):
    """Returns [(page_number, text), ...]"""
    reader = PdfReader(path)
    return [(i + 1, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages)]

def chunk_text(text: str, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

def ingest_pdf(path: str) -> int:
    name = Path(path).name
    ids, texts, metas = [], [], []

    for page_no, text in load_pdf(path):
        for j, chunk in enumerate(chunk_text(text)):
            ids.append(f"{name}-p{page_no}-c{j}")
            texts.append(chunk)
            metas.append({"source": name, "page": page_no})

    if not texts:
        print(f"No text found in {name} (scanned PDF?)")
        return 0

    # embed + store in batches so big PDFs don't blow memory
    B = 64
    for i in range(0, len(texts), B):
        collection.upsert(
            ids=ids[i:i+B],
            documents=texts[i:i+B],
            embeddings=embed(texts[i:i+B]),
            metadatas=metas[i:i+B],
        )
    return len(texts)

if __name__ == "__main__":
    for pdf in Path("data").glob("*.pdf"):
        n = ingest_pdf(str(pdf))
        print(f"{pdf.name}: {n} chunks stored")
    print("Total in DB:", collection.count())