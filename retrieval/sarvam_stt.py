import os
from pathlib import Path

from dotenv import load_dotenv
from sarvamai import SarvamAI


ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

API_KEY = os.getenv("SARVAM_API_KEY")

if not API_KEY:
    raise RuntimeError("SARVAM_API_KEY not found in .env")


client = SarvamAI(api_subscription_key=API_KEY)


def transcribe_audio(audio_path: str):

    with open(audio_path, "rb") as audio_file:

        response = client.speech_to_text.transcribe(
            file=audio_file,
            model="saaras:v3",
            language_code="ta-IN"
        )

    return response.transcript


if __name__ == "__main__":

    print("=" * 60)
    print("SARVAM SPEECH-TO-TEXT TEST")
    print("=" * 60)

    audio_path = input("\nEnter audio file path: ").strip()

    if not os.path.exists(audio_path):
        print("Audio file not found.")
        exit()

    print("\nTranscribing...\n")

    transcript = transcribe_audio(audio_path)

    print("=" * 60)
    print("TRANSCRIPT")
    print("=" * 60)
    print(transcript)