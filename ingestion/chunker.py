import re
from typing import List, Dict


def clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fixed_size_chunks(text: str, chunk_size: int = 500) -> List[str]:
    text = clean_text(text)

    return [
        text[i:i + chunk_size]
        for i in range(0, len(text), chunk_size)
        if text[i:i + chunk_size].strip()
    ]


def fixed_overlap_chunks(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> List[str]:

    text = clean_text(text)

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]

        if chunk.strip():
            chunks.append(chunk)

    return chunks


def sentence_chunks(text: str) -> List[str]:
    text = clean_text(text)

    sentences = re.split(r"(?<=[.!?।])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def paragraph_chunks(text: str) -> List[str]:
    """
    Paragraph-aware chunking.

    Attempts to preserve paragraph boundaries before
    falling back to sentence-based splitting.
    """

    paragraphs = re.split(r"\n\s*\n+", text)

    paragraphs = [
        clean_text(p)
        for p in paragraphs
        if clean_text(p)
    ]

    return paragraphs


def semantic_like_chunks(
    text: str,
    max_chars: int = 700
) -> List[str]:
    """
    Lightweight semantic-style chunking.

    Groups consecutive sentences together while keeping
    chunks below a target size.

    True embedding-based semantic chunking will be added
    later when the embedding model is installed.
    """

    sentences = sentence_chunks(text)

    chunks = []
    current = ""

    for sentence in sentences:

        if not current:
            current = sentence

        elif len(current) + len(sentence) + 1 <= max_chars:
            current += " " + sentence

        else:
            chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def metadata_chunk(
    text: str,
    query_id: int,
    source_lang: str,
    target_lang: str,
    selected: int,
    passage_id: int,
    query: str = "",
    answer: str = ""
) -> Dict:

    return {
        "text": clean_text(text),
        "metadata": {
            "query_id": query_id,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "passage_id": passage_id,
            "is_selected": selected,
            "query": query,
            "answer": answer
        }
    }


def create_all_strategies(
    text: str,
    query_id: int,
    source_lang: str,
    target_lang: str,
    selected: int,
    passage_id: int,
    query: str = "",
    answer: str = ""
) -> List[Dict]:

    strategies = {
        "fixed": fixed_size_chunks(text),
        "fixed_overlap": fixed_overlap_chunks(text),
        "sentence": sentence_chunks(text),
        "paragraph": paragraph_chunks(text),
        "semantic": semantic_like_chunks(text)
    }

    chunks = []

    for strategy_name, strategy_chunks in strategies.items():

        for chunk_id, chunk in enumerate(strategy_chunks):

            if not chunk.strip():
                continue

            chunks.append({
                "text": chunk,
                "strategy": strategy_name,
                "chunk_id": chunk_id,
                "metadata": {
                    "query_id": query_id,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "passage_id": passage_id,
                    "is_selected": selected,
                    "query": query,
                    "answer": answer
                }
            })

    return chunks


if __name__ == "__main__":

    sample = """
    செயற்கை நுண்ணறிவு என்பது இயந்திரங்களுக்கு மனிதர்களைப்
    போல சிந்திக்கவும் கற்றுக்கொள்ளவும் உதவும் தொழில்நுட்பமாகும்.

    இது பல்வேறு துறைகளில் பயன்படுத்தப்படுகிறது.

    கல்வி, மருத்துவம் மற்றும் தொழில்துறையில் இதன் பயன்பாடு
    வேகமாக வளர்ந்து வருகிறது.
    """

    chunks = create_all_strategies(
        text=sample,
        query_id=1,
        source_lang="eng_Latn",
        target_lang="tam_Taml",
        selected=1,
        passage_id=1
    )

    print(f"Generated {len(chunks)} chunks.")

    strategies = {}

    for chunk in chunks:
        strategy = chunk["strategy"]
        strategies[strategy] = strategies.get(strategy, 0) + 1

    print("\nChunks by strategy:")

    for strategy, count in strategies.items():
        print(f"{strategy}: {count}")