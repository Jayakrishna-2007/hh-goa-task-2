from sarvam_stt import transcribe_audio
from rag_answer import generate_answer


if __name__ == "__main__":

    print("=" * 60)
    print("HH GOA 2026 VOICE RAG")
    print("=" * 60)

    audio_path = input("\nEnter audio file path: ").strip()

    print("\n🎙️ Transcribing with Sarvam...\n")

    transcript = transcribe_audio(audio_path)

    print("📝 Transcript:")
    print(transcript)

    print("\n🔎 Running RAG pipeline...\n")

    result = generate_answer(transcript)

    print("=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("METRICS")
    print("=" * 60)

    print("Confidence:", result["confidence"])
    print("Grounded:", result["grounded"])
    print("Retrieval latency:", result["retrieval_latency_ms"], "ms")
    print("Generation latency:", result["generation_latency_ms"], "ms")
    print("Total latency:", result["latency_ms"], "ms")
    print("Retry count:", result["retry_count"])

    print("\nSources:")
    for source in result["sources"]:
        print(source)