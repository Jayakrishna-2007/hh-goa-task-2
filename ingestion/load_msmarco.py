from datasets import load_dataset

print("Loading Tamil MSMARCO-XI validation data...")

dataset = load_dataset(
    "ai4bharat/MSMARCO-XI",
    data_files="validation/tamval.parquet"
)

data = dataset["train"]

print(f"Loaded {len(data)} records.")

# Inspect the first few records
for i in range(3):
    item = data[i]

    print("\n" + "=" * 60)
    print(f"Record {i + 1}")
    print("=" * 60)

    print("Query:", item["query"])
    print("Answer:", item["Answer"])

    passages = item["passages"]

    print("\nNumber of passages:", len(passages["Translated_passages"]))

    for j, passage in enumerate(passages["Translated_passages"]):
        selected = passages["is_selected"][j]

        print(f"\nPassage {j + 1}")
        print("Selected:", selected)
        print("Text:", passage[:300])