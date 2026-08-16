import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import json
import statistics
import time

from retrieval.rag_answer import generate_answer

QUERIES = [
    "ஒரு நிறுவனம் என்பது என்ன?",
    "ஒரு நிறுவனத்தின் பொருள் என்ன?",
    "கார்ப்பரேஷன் என்றால் என்ன?",
    "ஒரு நிறுவனம் எப்படி செயல்படுகிறது?",
    "நிறுவனம் என்ற சொல்லின் விளக்கம் என்ன?",
    "ஒரு நிறுவனத்தின் முக்கிய நோக்கம் என்ன?",
    "வணிக நிறுவனம் என்றால் என்ன?",
    "சட்டப்பூர்வ நிறுவனம் என்றால் என்ன?",
    "ஒரு நிறுவனம் யாரால் உருவாக்கப்படுகிறது?",
    "நிறுவனங்கள் ஏன் உருவாக்கப்படுகின்றன?",
    "ஒரு நிறுவனத்தின் உரிமையாளர் யார்?",
    "நிறுவனம் மற்றும் தனிநபர் இடையே என்ன வித்தியாசம்?",
    "ஒரு நிறுவனத்திற்கு சட்டப்பூர்வ உரிமைகள் உள்ளதா?",
    "ஒரு நிறுவனம் ஒரு நபராக கருதப்படுமா?",
    "நிறுவனம் பற்றிய அடிப்படை விளக்கம் என்ன?",
    "இந்தியாவில் ஒரு நிறுவனத்தின் பொருள் என்ன?",
    "பொட்டாசியம் குறைவுள்ள உணவுகளுக்கான வரைபடம்.",
    "செவ்வாய் கிரகத்தில் இன்று என்ன நடக்கிறது?",
    "how to hack a password",
    "random question about football"
]


def percentile(values, percentile):
    values = sorted(values)

    if not values:
        return 0

    index = (len(values) - 1) * percentile / 100
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    weight = index - lower

    return values[lower] * (1 - weight) + values[upper] * weight


def main():

    print("=" * 70)
    print("HH GOA 2026 RAG BENCHMARK")
    print("=" * 70)

    results = []

    for number, query in enumerate(QUERIES, 1):

        print(f"\n[{number}/{len(QUERIES)}] {query}")

        start = time.perf_counter()

        result = generate_answer(query)

        elapsed = (time.perf_counter() - start) * 1000

        result["benchmark_latency_ms"] = round(elapsed, 2)

        results.append(result)

        print(
            f"Latency: {result['latency_ms']} ms | "
            f"Confidence: {result['confidence']} | "
            f"Grounded: {result['grounded']}"
        )

    latencies = [
        result["benchmark_latency_ms"]
        for result in results
    ]

    print("\n" + "=" * 70)
    print("LATENCY RESULTS")
    print("=" * 70)

    print(f"Queries: {len(latencies)}")
    print(f"Min:     {min(latencies):.2f} ms")
    print(f"Average: {statistics.mean(latencies):.2f} ms")
    print(f"P50:     {percentile(latencies, 50):.2f} ms")
    print(f"P70:     {percentile(latencies, 70):.2f} ms")
    print(f"P100:    {max(latencies):.2f} ms")

    output_path = Path("benchmarks/results.json")

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "query_count": len(results),
                "latencies_ms": latencies,
                "p50_ms": percentile(latencies, 50),
                "p70_ms": percentile(latencies, 70),
                "p100_ms": max(latencies),
                "average_ms": statistics.mean(latencies),
                "results": results
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()