from pathlib import Path

INPUT_FILE = Path("d2l_toc_titles.txt")
OUTPUT_FILE = Path("d2l_keywords_cleaned.txt")

GENERIC_TITLES = {
    "training",
    "prediction",
    "model",
    "implementation",
    "implementation from scratch",
    "concise implementation",
    "reading the dataset",
    "loading",
    "putting it all together",
    "basics",
    "utilities",
    "functions",
    "classes",
    "discussion",
    "an example",
    "example",
    "definition",
    "definitions",
    "properties",
    "overview",
    "getting started",
    "data preparation",
    "data preprocessing",
    "downloading the dataset",
    "defining the model",
    "initializing model parameters",
    "training and prediction",
    "training and evaluating the model",
}

def normalize_title(title: str) -> str:
    return " ".join(title.strip().split()).lower()

lines = INPUT_FILE.read_text(encoding="utf-8").splitlines()

cleaned_titles = []
seen = set()

for line in lines:
    normalized = normalize_title(line)

    if not normalized:
        continue

    if normalized in GENERIC_TITLES:
        continue

    if normalized in seen:
        continue

    seen.add(normalized)
    cleaned_titles.append(normalized)

OUTPUT_FILE.write_text(
    "\n".join(cleaned_titles),
    encoding="utf-8"
)

print(f"Original entries: {len(lines)}")
print(f"Cleaned entries: {len(cleaned_titles)}")
print(f"Saved to: {OUTPUT_FILE}")