from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


MODEL_NAME = "BAAI/bge-m3"
COLLECTION_NAME = "tamil_rag"


print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

print("Connecting to Qdrant...")
qdrant = QdrantClient(path="data/qdrant")


def search(query: str, limit: int = 5):

    query_vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit
    ).points

    return results


if __name__ == "__main__":

    query = input("\nEnter your Tamil question: ")

    results = search(query)

    print("\n" + "=" * 60)
    print("SEARCH RESULTS")
    print("=" * 60)

    for i, result in enumerate(results, 1):

        payload = result.payload

        print(f"\nResult {i}")
        print("Score:", round(result.score, 4))
        print("Strategy:", payload.get("strategy"))
        print("Text:", payload.get("text", "")[:500])

        print("Query ID:",
              payload.get("metadata", {}).get("query_id"))