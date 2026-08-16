import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

CHUNKS_FILE = Path("data/chunks/tamil_chunks.jsonl")
COLLECTION_NAME = "tamil_rag"

MODEL_NAME = "BAAI/bge-m3"


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded.")


# --------------------------------------------------
# LOAD CHUNKS
# --------------------------------------------------

print("Loading chunks...")

chunks = []

with open(CHUNKS_FILE, "r", encoding="utf-8") as f:

    for line in f:
        chunks.append(json.loads(line))

print(f"Loaded {len(chunks)} chunks.")


# --------------------------------------------------
# CREATE EMBEDDINGS
# --------------------------------------------------

texts = [chunk["text"] for chunk in chunks]

print("Generating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Embeddings generated.")

print("Embedding dimension:", embeddings.shape[1])


# --------------------------------------------------
# CREATE LOCAL QDRANT DATABASE
# --------------------------------------------------

qdrant_path = Path("data/qdrant")

qdrant = QdrantClient(path=str(qdrant_path))


# --------------------------------------------------
# CREATE COLLECTION
# --------------------------------------------------

if qdrant.collection_exists(COLLECTION_NAME):

    print("Existing collection found. Recreating it...")

    qdrant.delete_collection(COLLECTION_NAME)


qdrant.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=embeddings.shape[1],
        distance=Distance.COSINE
    )
)


# --------------------------------------------------
# INSERT VECTORS
# --------------------------------------------------

print("Inserting vectors into Qdrant...")

points = []

for i, (chunk, embedding) in enumerate(
    zip(chunks, embeddings)
):

    points.append(
        PointStruct(
            id=i,
            vector=embedding.tolist(),
            payload=chunk
        )
    )


qdrant.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)


# --------------------------------------------------
# VERIFY
# --------------------------------------------------

info = qdrant.get_collection(COLLECTION_NAME)

print("\n" + "=" * 60)
print("VECTOR INDEX COMPLETE")
print("=" * 60)

print("Collection:", COLLECTION_NAME)
print("Vectors:", info.points_count)
print("Dimension:", embeddings.shape[1])
print("Database:", qdrant_path)