from datasets import load_dataset
from chunker import create_all_strategies
import json
import os


print("Loading Tamil MSMARCO-XI validation data...")

dataset = load_dataset(
    "ai4bharat/MSMARCO-XI",
    data_files="validation/tamval.parquet"
)

data = dataset["train"]

LIMIT = 100

print(f"Dataset contains {len(data)} records.")
print(f"Processing first {LIMIT} records...\n")


all_chunks = []


for record_index in range(min(LIMIT, len(data))):

    item = data[record_index]

    query_id = item["query_id"]
    query = item["query"]
    answer = item["Answer"]

    source_lang = item["source_lang"]
    target_lang = item["target_lang"]

    passages = item["passages"]

    translated_passages = passages["Translated_passages"]
    selected_flags = passages["is_selected"]

    for passage_index, text in enumerate(translated_passages):

        chunks = create_all_strategies(
            text=text,
            query_id=query_id,
            source_lang=source_lang,
            target_lang=target_lang,
            selected=selected_flags[passage_index],
            passage_id=passage_index,
            query=query,
            answer=answer
        )

        all_chunks.extend(chunks)


# ---------------------------------------------------------
# SAVE CHUNKS
# ---------------------------------------------------------

output_dir = os.path.join("data", "chunks")
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    "tamil_chunks.jsonl"
)


with open(output_file, "w", encoding="utf-8") as f:

    for chunk in all_chunks:

        f.write(
            json.dumps(
                chunk,
                ensure_ascii=False
            )
            + "\n"
        )


# ---------------------------------------------------------
# RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("CHUNKING COMPLETE")
print("=" * 60)

print("Records processed:", min(LIMIT, len(data)))
print("Total chunks:", len(all_chunks))

print("\nChunks by strategy:")

strategies = {}

for chunk in all_chunks:

    strategy = chunk["strategy"]

    strategies[strategy] = strategies.get(strategy, 0) + 1


for strategy, count in strategies.items():

    print(f"{strategy}: {count}")


print("\nSaved to:")
print(output_file)

print("\nFile size:")

file_size = os.path.getsize(output_file)

print(f"{file_size / (1024 * 1024):.2f} MB")