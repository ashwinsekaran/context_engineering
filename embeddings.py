import os
import math
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

def embed(text: str) -> list[float]:
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return resp.data[0].embedding

def cosine_similarity(a: list[float], b: list[float]) -> float:
    # Cosine similarity: 1.0 = very similar, 0 = unrelated, -1 = opposite (rare in practice)
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)

if __name__ == "__main__":
    s1 = "What does RAG mean?"
    s2 = "Explain the meaning of RAG."
    s3 = "How do I cook pasta?"

    e1 = embed(s1)
    e2 = embed(s2)
    e3 = embed(s3)

    print("Similarity(s1, s2):", round(cosine_similarity(e1, e2), 4))
    print("Similarity(s1, s3):", round(cosine_similarity(e1, e3), 4))
    print("Similarity(s2, s3):", round(cosine_similarity(e2, e3), 4))