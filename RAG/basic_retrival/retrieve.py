from config import TOP_K
from embeddings import embed
from ingest import collection

print("Chunks in DB:", collection.count())

def retrieve(question: str, k: int = TOP_K):
    res = collection.query(
        query_embeddings=embed([question]),
        n_results=k,
    )
    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        results.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "score": round(1 - dist, 3),   # cosine similarity (higher = closer)
        })
    return results

if __name__ == "__main__":
    q = input("Question: ")
    for r in retrieve(q):
        print(f"\n[{r['score']}] {r['source']} p.{r['page']}\n{r['text'][:300]}...")