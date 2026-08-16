from datasets import load_dataset

print("Loading Tamil validation split...")

dataset = load_dataset(
    "ai4bharat/MSMARCO-XI",
    data_files="validation/tamval.parquet"
)

print("\nDataset loaded!")
print(dataset)

print("\nColumns:")
print(dataset["train"].column_names)

print("\nFirst example:")
print(dataset["train"][0])