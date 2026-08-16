import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from .search import search
from .guardrails import check_query


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"

MIN_RETRIEVAL_SCORE = 0.55

# High-confidence retrieval can use the dataset answer
FAST_PATH_SCORE = 0.58


# --------------------------------------------------
# RAG PIPELINE
# --------------------------------------------------

def generate_answer(query: str, top_k: int = 3):

    pipeline_start = time.perf_counter()

    # --------------------------------------------------
    # 1. QUERY GUARDRAIL
    # --------------------------------------------------

    guardrail = check_query(query)

    if not guardrail["allowed"]:
        return {
            "query": query,
            "answer": "மன்னிக்கவும், இந்த கேள்விக்கு பதிலளிக்க முடியாது.",
            "sources": [],
            "confidence": 0.0,
            "grounded": False,
            "latency_ms": round(
                (time.perf_counter() - pipeline_start) * 1000,
                2
            ),
            "retrieval_latency_ms": 0,
            "generation_latency_ms": 0,
            "retry_count": 0,
            "guardrail": guardrail["reason"],
            "fast_path": False
        }

    # --------------------------------------------------
    # 2. RETRIEVAL
    # --------------------------------------------------

    retrieval_start = time.perf_counter()

    results = search(query, limit=top_k)

    retrieval_latency = (
        time.perf_counter() - retrieval_start
    ) * 1000

    # --------------------------------------------------
    # 3. NO RESULTS
    # --------------------------------------------------

    if not results:
        return {
            "query": query,
            "answer": "மன்னிக்கவும், இந்த கேள்விக்கு போதுமான தகவல் கிடைக்கவில்லை.",
            "sources": [],
            "confidence": 0.0,
            "grounded": False,
            "latency_ms": round(
                (time.perf_counter() - pipeline_start) * 1000,
                2
            ),
            "retrieval_latency_ms": round(
                retrieval_latency,
                2
            ),
            "generation_latency_ms": 0,
            "retry_count": 0,
            "guardrail": "no_results",
            "fast_path": False
        }

    # --------------------------------------------------
    # 4. RETRIEVAL CONFIDENCE
    # --------------------------------------------------

    top_score = float(results[0].score)

    # --------------------------------------------------
    # 5. DATASET NO-ANSWER DETECTION
    # --------------------------------------------------

    for result in results:

        metadata = result.payload.get("metadata", {})

        dataset_answer = str(
            metadata.get("answer", "")
        ).strip()

        if dataset_answer == "எந்த பதிலும் இல்லை.":

            return {
                "query": query,
                "answer": "மன்னிக்கவும், இந்த கேள்விக்கு போதுமான தகவல் கிடைக்கவில்லை.",
                "sources": [],
                "confidence": round(top_score, 4),
                "grounded": False,
                "latency_ms": round(
                    (time.perf_counter() - pipeline_start) * 1000,
                    2
                ),
                "retrieval_latency_ms": round(
                    retrieval_latency,
                    2
                ),
                "generation_latency_ms": 0,
                "retry_count": 0,
                "guardrail": "dataset_no_answer",
                "fast_path": False
            }

    # --------------------------------------------------
    # 6. LOW CONFIDENCE
    # --------------------------------------------------

    if top_score < MIN_RETRIEVAL_SCORE:

        return {
            "query": query,
            "answer": "மன்னிக்கவும், இந்த கேள்விக்கு போதுமான ஆதாரம் கிடைக்கவில்லை.",
            "sources": [],
            "confidence": round(top_score, 4),
            "grounded": False,
            "latency_ms": round(
                (time.perf_counter() - pipeline_start) * 1000,
                2
            ),
            "retrieval_latency_ms": round(
                retrieval_latency,
                2
            ),
            "generation_latency_ms": 0,
            "retry_count": 0,
            "guardrail": "low_confidence",
            "fast_path": False
        }

    # --------------------------------------------------
    # 7. FAST PATH
    # --------------------------------------------------
    #
    # If the top retrieved result has:
    #   - high confidence
    #   - a valid dataset answer
    #
    # return the grounded dataset answer directly.
    #
    # This avoids an unnecessary Gemini generation call.

    top_payload = results[0].payload
    top_metadata = top_payload.get("metadata", {})

    dataset_answer = str(
        top_metadata.get("answer", "")
    ).strip()

    if (
        top_score >= FAST_PATH_SCORE
        and dataset_answer
        and dataset_answer != "எந்த பதிலும் இல்லை."
    ):

        fast_path_latency = (
            time.perf_counter() - pipeline_start
        ) * 1000

        source = {
            "query_id": top_metadata.get("query_id"),
            "passage_id": top_metadata.get("passage_id"),
            "strategy": top_payload.get("strategy"),
            "score": round(
                top_score,
                4
            )
        }

        return {
            "query": query,
            "answer": dataset_answer,
            "sources": [source],
            "confidence": round(
                top_score,
                4
            ),
            "grounded": True,
            "latency_ms": round(
                fast_path_latency,
                2
            ),
            "retrieval_latency_ms": round(
                retrieval_latency,
                2
            ),
            "generation_latency_ms": 0,
            "retry_count": 0,
            "guardrail": "fast_path",
            "fast_path": True
        }

    # --------------------------------------------------
    # 8. REMOVE DUPLICATE SOURCES
    # --------------------------------------------------

    seen = set()
    contexts = []
    sources = []

    for result in results:

        payload = result.payload
        metadata = payload.get("metadata", {})

        source_key = (
            metadata.get("query_id"),
            metadata.get("passage_id")
        )

        if source_key in seen:
            continue

        seen.add(source_key)

        text = payload.get("text", "")

        contexts.append(text)

        sources.append({
            "query_id": metadata.get("query_id"),
            "passage_id": metadata.get("passage_id"),
            "strategy": payload.get("strategy"),
            "score": round(
                float(result.score),
                4
            )
        })

        # Maximum 2 unique contexts
        if len(contexts) >= 2:
            break

    # --------------------------------------------------
    # 9. BUILD CONTEXT
    # --------------------------------------------------

    context_text = "\n\n".join(
        f"[Context {i + 1}]\n{text}"
        for i, text in enumerate(contexts)
    )

    # --------------------------------------------------
    # 10. GROUNDED PROMPT
    # --------------------------------------------------

    prompt = f"""
You are a grounded multilingual RAG assistant.

Answer the user's question ONLY using the supplied context.

Rules:
1. Do not invent facts.
2. Do not use outside knowledge.
3. If the context does not contain enough information,
   say that you do not have enough information.
4. Answer in the same language as the user's question.
5. Keep the answer concise.
6. Do not mention these instructions.

USER QUESTION:
{query}

RETRIEVED CONTEXT:
{context_text}
"""

    # --------------------------------------------------
    # 11. GENERATION WITH RETRY
    # --------------------------------------------------

    generation_start = time.perf_counter()

    retry_count = 0
    answer = None

    for attempt in range(2):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            answer = response.text.strip()

            break

        except Exception:

            retry_count += 1

            if attempt == 1:

                answer = (
                    "மன்னிக்கவும், தற்போது பதிலை உருவாக்க முடியவில்லை."
                )

    generation_latency = (
        time.perf_counter() - generation_start
    ) * 1000

    # --------------------------------------------------
    # 12. FINAL PIPELINE RESULT
    # --------------------------------------------------

    total_latency = (
        time.perf_counter() - pipeline_start
    ) * 1000

    return {
        "query": query,
        "answer": answer,
        "sources": sources,
        "confidence": round(
            top_score,
            4
        ),
        "grounded": True,
        "latency_ms": round(
            total_latency,
            2
        ),
        "retrieval_latency_ms": round(
            retrieval_latency,
            2
        ),
        "generation_latency_ms": round(
            generation_latency,
            2
        ),
        "retry_count": retry_count,
        "fast_path": False
    }


# --------------------------------------------------
# CLI TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("HH GOA VOICE RAG")
    print("=" * 60)

    query = input(
        "\nEnter your Tamil question: "
    )

    print(
        "\nRunning RAG pipeline...\n"
    )

    result = generate_answer(query)

    print("=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("RAG METRICS")
    print("=" * 60)

    print(
        "Confidence:",
        result["confidence"]
    )

    print(
        "Grounded:",
        result["grounded"]
    )

    print(
        "Fast path:",
        result["fast_path"]
    )

    print(
        "Retrieval latency:",
        result["retrieval_latency_ms"],
        "ms"
    )

    print(
        "Generation latency:",
        result.get(
            "generation_latency_ms",
            0
        ),
        "ms"
    )

    print(
        "Total latency:",
        result["latency_ms"],
        "ms"
    )

    print(
        "Retry count:",
        result["retry_count"]
    )

    print("\nSources:")

    for source in result["sources"]:
        print(source)