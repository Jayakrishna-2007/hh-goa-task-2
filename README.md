# 🎙️ HH Goa 2026 Voice RAG

A **Voice-Enabled Retrieval-Augmented Generation (RAG)** system built for the Hacker House Goa 2026 Shortlisting Challenge.

The system allows a user to ask a question using their voice, transcribes the speech using **Sarvam AI**, retrieves relevant information from the **MSMARCO-XI** dataset using multilingual embeddings and **Qdrant**, and produces a grounded answer.

---

## 🚀 Overview

### Pipeline

```text
🎙️ Voice Input
      ↓
🗣️ Sarvam Speech-to-Text
      ↓
📝 Transcribed Query
      ↓
✂️ Multi-Strategy Chunking
      ↓
🔢 BGE-M3 Embeddings
      ↓
🗄️ Qdrant Vector Search
      ↓
🛡️ Guardrails + Relevance Check
      ↓
🧠 Grounded Answer Generation
      ↓
💬 Final Answer + Sources + Metrics
```

The system is designed to prioritize **grounded answers**, low latency, and safe handling of unsupported or inappropriate queries.

---

## ✨ Features

* 🎙️ Voice-based question input
* 🗣️ Speech-to-text using **Sarvam AI**
* 🌐 Tamil-language RAG pipeline
* 🔎 Semantic vector retrieval
* 🧠 Multilingual **BGE-M3** embeddings
* 🗄️ Local **Qdrant** vector database
* ✂️ Multiple chunking strategies
* 🛡️ Query guardrails
* 🚫 Unsafe-query rejection
* 🚫 Low-confidence / unsupported-query handling
* 📚 Source tracking
* ⚡ Fast-path responses for highly confident dataset matches
* 📊 P50 / P70 / P100 latency benchmarking
* 🌐 Browser-based voice interface
* 📱 Mobile-friendly frontend

---

## 🧩 Technology Stack

| Component       | Technology            |
| --------------- | --------------------- |
| Frontend        | HTML, CSS, JavaScript |
| Backend         | FastAPI               |
| Speech-to-Text  | Sarvam AI             |
| Embeddings      | BAAI/bge-m3           |
| Vector Database | Qdrant                |
| Dataset         | AI4Bharat MSMARCO-XI  |
| Generation      | Gemini 3.5 Flash-Lite |
| Language        | Python                |
| API Server      | Uvicorn               |

---

## 📚 Dataset

The system uses the **AI4Bharat MSMARCO-XI** dataset.

Dataset:

`ai4bharat/MSMARCO-XI`

For the current implementation, the Tamil validation data was used to build the retrieval corpus.

The dataset provides:

* Queries
* Answers
* Passage information
* Source and target language metadata
* Query IDs
* Passage selection information

---

## ✂️ Chunking Strategy

The project implements multiple chunking strategies rather than relying on a single fixed splitter.

### 1. Fixed-Size Chunking

Splits text into chunks of a predefined character size.

```text
Text → 500-character chunks
```

### 2. Fixed-Size Overlap Chunking

Uses overlapping windows so information near chunk boundaries is preserved.

```text
Chunk 1: ██████████
Chunk 2:      ██████████
              ↑ overlap
```

### 3. Sentence Chunking

Splits content around sentence boundaries.

This helps preserve complete semantic units.

### 4. Paragraph Chunking

Groups content according to paragraph boundaries where available.

### 5. Semantic-Like Chunking

Groups related sentences together until a maximum chunk size is reached.

This provides larger contextual units while maintaining sentence boundaries.

### Metadata-Aware Retrieval

Each chunk stores metadata including:

* Query ID
* Source language
* Target language
* Passage ID
* Selection status
* Original query
* Dataset answer
* Chunking strategy
* Chunk ID

This allows retrieved information to remain traceable back to the original dataset.

---

## 🔎 Retrieval

The retrieval pipeline uses:

### Embedding Model

```text
BAAI/bge-m3
```

BGE-M3 generates multilingual vector representations for semantic search.

### Vector Database

```text
Qdrant
```

The generated vectors are stored locally in a Qdrant collection.

```text
Query
  ↓
BGE-M3
  ↓
Query Vector
  ↓
Qdrant
  ↓
Top-K Results
```

Retrieved results are deduplicated using their dataset query and passage identifiers before being passed into the answering stage.

---

## 🧠 Answer Generation

The system uses:

```text
Gemini 3.5 Flash-Lite
```

for grounded answer generation when a direct dataset answer is not available through the fast path.

The generation prompt instructs the model to:

* Use retrieved context
* Avoid unsupported claims
* Answer only from available evidence
* Avoid hallucination
* Admit when the information is insufficient

---

## ⚡ Fast Path

For highly confident retrieval results, the system can return the dataset's existing answer directly instead of making an additional generation request.

This reduces latency while preserving the original grounded answer.

The current fast-path threshold is based on retrieval confidence.

---

## 🛡️ Guardrails

The system includes multiple safety and reliability checks.

### Invalid Queries

Empty or excessively long queries are rejected.

### Unsafe Queries

Queries containing unsafe patterns such as:

```text
hacking
malware
ransomware
phishing
password theft
weapons
explosives
```

are rejected before retrieval.

### Low-Confidence Retrieval

If retrieval confidence is below the configured threshold, the system does not generate an unsupported answer.

### Dataset No-Answer Detection

The pipeline recognizes dataset entries explicitly indicating that no answer is available.

### Grounding

Answers are marked with a `grounded` status so the frontend and evaluation system can distinguish grounded responses from rejected or unsupported queries.

---

## 📊 Evaluation

The project includes a benchmark harness under:

```text
benchmarks/benchmark_rag.py
```

The benchmark evaluates multiple queries covering:

* Normal information requests
* Different Tamil queries
* Dataset no-answer cases
* Unsafe queries
* Off-topic queries

### Current RAG Benchmark

| Metric  |    Result |
| ------- | --------: |
| Queries |        20 |
| Average | 181.22 ms |
| P50     | 180.82 ms |
| P70     | 186.06 ms |
| P100    | 288.90 ms |

Detailed benchmark results are stored in:

```text
benchmarks/results.json
```

> **Note:** These RAG latency measurements cover the retrieval/answering pipeline. External speech-to-text network latency is measured separately because Sarvam STT is an external API call.

---

## 🏗️ Project Structure

```text
hh-goa-task-2/
│
├── backend/
│   └── main.py
│
├── benchmarks/
│   ├── benchmark_rag.py
│   └── results.json
│
├── data/
│   ├── chunks/
│   └── qdrant/
│
├── frontend/
│   └── index.html
│
├── ingestion/
│   ├── chunker.py
│   └── build_chunks.py
│
├── retrieval/
│   ├── search.py
│   ├── rag_answer.py
│   ├── guardrails.py
│   ├── sarvam_stt.py
│   └── voice_rag.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🔌 API

### Health Check

```http
GET /health
```

### Text Query

```http
POST /query
```

Example:

```json
{
  "query": "ஒரு நிறுவனம் என்பது என்ன?"
}
```

### Voice Query

```http
POST /voice-query
```

Accepts an audio file and returns:

```json
{
  "transcript": "...",
  "answer": "...",
  "sources": [],
  "confidence": 0.76,
  "grounded": true,
  "retrieval_latency_ms": 0,
  "generation_latency_ms": 0,
  "rag_latency_ms": 0,
  "retry_count": 0,
  "fast_path": true
}
```

---

## 💻 Local Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd hh-goa-task-2
```

### 2. Create and activate the virtual environment

Windows PowerShell:

```powershell
python -m venv backend/.venv
.\backend\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
SARVAM_API_KEY=your_sarvam_api_key
```

**Never commit `.env` to GitHub.**

The repository already ignores:

```text
.env
backend/.venv/
data/qdrant/
data/audio/
__pycache__/
```

### 5. Start the API

From the project root:

```powershell
uvicorn backend.main:app --reload
```

### 6. Open the application

```text
http://127.0.0.1:8000/app
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 🎙️ Using the Demo

1. Open the Voice RAG web interface.
2. Allow microphone access.
3. Speak a question.
4. Stop recording.
5. Click **Run Voice RAG**.
6. The system:

   * Transcribes the voice
   * Searches the vector database
   * Applies guardrails
   * Generates or retrieves a grounded answer
   * Displays sources and latency metrics

Audio files can also be uploaded directly through the interface.

---

## 📈 Example Flow

```text
User:
"ஒரு நிறுவனம் என்பது என்ன?"

        ↓

Sarvam STT

        ↓

"ஒரு நிறுவனம் என்பது என்ன?"

        ↓

BGE-M3 Embedding

        ↓

Qdrant Semantic Search

        ↓

Relevant MSMARCO-XI Passage

        ↓

Grounding / Guardrails

        ↓

Fast Path / Gemini

        ↓

Tamil Answer

        ↓

Answer + Confidence + Sources + Metrics
```

---

## 🎯 Design Goals

The project focuses on four major goals:

### 1. Grounding

The system should answer from retrieved evidence rather than inventing information.

### 2. Latency

The RAG pipeline is benchmarked across multiple queries instead of reporting only a single best-case request.

### 3. Safety

Unsafe, invalid, and unsupported questions are handled before producing an answer.

### 4. Traceability

Retrieved results retain metadata so answers can be traced back to their source passages.

---

## 🚧 Current Scope

The current implementation focuses on the Tamil validation subset of MSMARCO-XI.

The architecture is designed so additional language datasets and speech recognition configurations can be integrated later.

---

## 🏆 Hacker House Goa 2026

Built for the **Hacker House Goa 2026 Shortlisting Challenge**.

**Tag:** `#RAGInGoa`

---

## 👥 Team

Add team member names and roles here before submission.

```text
Name — Role
Name — Role
Name — Role
```

---

## 📜 License

Add the project's chosen license before public release.
