import json

INPUT_FILE = "prompts/bioasq_training13b.json"      # original file
OUTPUT_FILE = INPUT_FILE.replace(".json", "_cleaned.json")      # cleaned file


def clean_dataset(input_path, output_path):

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned = []

    for item in data.get("questions", []):

        body = item.get("body")
        ideal_answer = item.get("ideal_answer")

        if body is None or ideal_answer is None:
            continue

        cleaned.append({
            "prompt": body,
            "ideal_answer": ideal_answer
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=2, ensure_ascii=False)

    print(f"Cleaned dataset saved to {output_path}")
    print(f"Total questions: {len(cleaned)}")


if __name__ == "__main__":
    clean_dataset(INPUT_FILE, OUTPUT_FILE)
