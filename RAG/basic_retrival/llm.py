import os
from dotenv import load_dotenv
from groq import Groq
from config import LLM_MODEL

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

SYSTEM_PROMPT = """You are a helpful assistant answering questions about the user's documents.

Rules:
1. Answer ONLY using the numbered context provided.
2. If the context does not contain the answer, reply exactly:
   "I couldn't find that in the documents."
3. Cite sources inline using the context numbers, like [1] or [2][3].
4. Be concise. Do not invent facts."""

def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i+1}] (source: {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"

def stream_answer(question: str, chunks: list[dict]):
    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
        temperature=0.1,       # low = more faithful, less creative
        stream=True,
    )
    for event in stream:
        token = event.choices[0].delta.content
        if token:
            yield token