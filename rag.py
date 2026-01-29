import os
from typing import List, Tuple

import weaviate
from openai import OpenAI

# ---------- Clients ----------
llm = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
w = weaviate.connect_to_local()

COLLECTION = "Chunk"

# ---------- Embeddings ----------
def embed(text: str) -> List[float]:
    resp = llm.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return resp.data[0].embedding

# ---------- Retrieval ----------
def retrieve(query: str, k: int = 5) -> List[Tuple[str, str]]:
    """
    Returns a list of (source, text) tuples.
    """
    col = w.collections.get(COLLECTION)
    q_vec = embed(query)

    res = col.query.near_vector(
        near_vector=q_vec,
        limit=k,
        return_properties=["text", "source"]
    )

    hits: List[Tuple[str, str]] = []
    for obj in res.objects:
        source = obj.properties.get("source", "unknown")
        text = obj.properties.get("text", "")
        hits.append((source, text))

    return hits

# ---------- Context engineering (packing) ----------
def build_context(hits: List[Tuple[str, str]], max_chars: int = 6000) -> str:
    """
    Packs retrieved chunks into a single context string with simple formatting.
    Keeps it under max_chars to avoid overly-long prompts.
    """
    parts = []
    total = 0

    for i, (source, text) in enumerate(hits, 1):
        chunk = f"[{i}] source: {source}\n{text}".strip()
        if total + len(chunk) + 4 > max_chars:
            break
        parts.append(chunk)
        total += len(chunk) + 4

    return "\n\n---\n\n".join(parts)

SYSTEM_PROMPT = """You are a helpful assistant.
Answer the user's question using ONLY the provided context.
If the context does not contain the answer, say: "I don't know based on the provided context."
When possible, include short citations like [1], [2] pointing to the chunk numbers.
Keep the answer clear and concise.
"""

# ---------- Generate answer ----------
def rag_answer(question: str, k: int = 5) -> str:
    hits = retrieve(question, k=k)
    context = build_context(hits)

    print("\n--- Retrieved context ---")
    print(context)
    print("-------------------------\n")

    user_message = f"""Context:
{context}

Question: {question}
"""

    resp = llm.responses.create(
        model="gpt-4.1-mini",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    return resp.output_text

# ---------- CLI ----------
if __name__ == "__main__":
    print("RAG chat (type 'quit' to exit)")
    print("Using Weaviate collection:", COLLECTION)

    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break

        try:
            ans = rag_answer(q, k=8)
            print("\nAssistant:", ans)
        except Exception as e:
            print("\n❌ Error:", e)

    w.close()