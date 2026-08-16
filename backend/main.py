from fastapi.staticfiles import StaticFiles
from pathlib import Path
import sys

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel

# Allow imports from the project root
ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from retrieval.rag_answer import generate_answer
from retrieval.sarvam_stt import transcribe_audio


app = FastAPI(
    title="HH Goa 2026 Voice RAG",
    description="Voice-enabled Retrieval-Augmented Generation system",
    version="1.0.0"
)

app.mount(
    "/app",
    StaticFiles(directory=ROOT_DIR / "frontend", html=True),
    name="frontend"
)

# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class TextQuery(BaseModel):
    query: str


# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "status": "online",
        "project": "HH Goa 2026 Voice RAG",
        "version": "1.0.0"
    }


# --------------------------------------------------
# HEALTH
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# TEXT RAG ENDPOINT
# --------------------------------------------------

@app.post("/query")
def query_rag(request: TextQuery):

    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    result = generate_answer(request.query)

    return result


# --------------------------------------------------
# VOICE RAG ENDPOINT
# --------------------------------------------------

@app.post("/voice-query")
async def voice_query(
    file: UploadFile = File(...)
):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Audio file is required."
        )

    # Save temporary audio file
    temp_dir = ROOT_DIR / "data" / "audio"
    temp_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = temp_dir / file.filename

    try:

        contents = await file.read()

        with open(temp_path, "wb") as audio_file:
            audio_file.write(contents)

        # -------------------------------
        # Speech-to-text
        # -------------------------------

        transcript = transcribe_audio(
            str(temp_path)
        )

        if not transcript.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not transcribe audio."
            )

        # -------------------------------
        # RAG
        # -------------------------------

        result = generate_answer(
            transcript
        )

        return {
            "transcript": transcript,
            "answer": result["answer"],
            "sources": result["sources"],
            "confidence": result["confidence"],
            "grounded": result["grounded"],
            "retrieval_latency_ms": result[
                "retrieval_latency_ms"
            ],
            "generation_latency_ms": result[
                "generation_latency_ms"
            ],
            "rag_latency_ms": result[
                "latency_ms"
            ],
            "retry_count": result[
                "retry_count"
            ],
            "fast_path": result.get(
                "fast_path",
                False
            )
        }

    finally:

        if temp_path.exists():
            temp_path.unlink()