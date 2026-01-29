import os
import weaviate
from openai import OpenAI

# ---- OpenAI client ----
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# ---- Weaviate v4 client (LOCAL) ----
w = weaviate.connect_to_local()

CLASS_NAME = "Chunk"

# ---- Embeddings ----
def embed(text: str) -> list[float]:
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return resp.data[0].embedding

# ---- Reset schema ----
def reset_schema():
    if w.collections.exists(CLASS_NAME):
        w.collections.delete(CLASS_NAME)

    w.collections.create(
        name=CLASS_NAME,
        vectorizer_config=None,  # IMPORTANT: we bring our own vectors
        properties=[
            weaviate.classes.config.Property(
                name="text",
                data_type=weaviate.classes.config.DataType.TEXT
            ),
            weaviate.classes.config.Property(
                name="source",
                data_type=weaviate.classes.config.DataType.TEXT
            ),
        ],
    )

# ---- Ingest ----
def add_chunk(text: str, source: str):
    col = w.collections.get(CLASS_NAME)
    col.data.insert(
        properties={
            "text": text,
            "source": source,
        },
        vector=embed(text),
    )

if __name__ == "__main__":
    reset_schema()

    docs = [
        ("RAG stands for Retrieval-Augmented Generation.", "notes"),
        ("A vector database stores embeddings and lets you search by meaning.", "notes"),
        ("Weaviate is a vector database that supports similarity search.", "notes"),
        ("Context engineering decides what information the model sees.", "notes"),
    ]

    for text, source in docs:
        add_chunk(text, source)

    print("✅ Stored documents in Weaviate")