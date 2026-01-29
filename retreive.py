import os
import weaviate
from openai import OpenAI

# ---- Clients ----
llm = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
w = weaviate.connect_to_local()

COLLECTION = "Chunk"

def embed(text: str) -> list[float]:
    resp = llm.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return resp.data[0].embedding

def retrieve(query: str, k: int = 3):
    col = w.collections.get(COLLECTION)

    q_vec = embed(query)

    res = col.query.near_vector(
        near_vector=q_vec,
        limit=k,
        return_properties=["text", "source"]
    )

    return res.objects

if __name__ == "__main__":
    query = "Explain RAG"
    results = retrieve(query)

    print("Query:", query)
    print("\nTop matches:\n")

    for i, obj in enumerate(results, 1):
        print(f"{i}. [{obj.properties['source']}] {obj.properties['text']}")