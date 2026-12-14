from ingest import collection
from embeddings import embed
import numpy as np
from retrieve import retrieve

for q in ["What is the EMI breakup?", "Which section allows interest deduction?"]:
    print(q)
    for r in retrieve(q, k=2):
        print("  ", r["score"], r["text"][:80].replace("\n", " "))

print("Chunks in DB:", collection.count())

# peek at what's actually stored
sample = collection.get(limit=5, include=["documents", "metadatas"])
for doc, meta in zip(sample["documents"], sample["metadatas"]):
    print(f"\n{meta} -> {doc[:150]!r}")

# do different questions produce different embeddings?
a = np.array(embed(["What is the leave policy?"]))
b = np.array(embed(["How do I reset my password?"]))
print("\nSimilarity between two different questions:", float((a @ b.T)[0][0]))

