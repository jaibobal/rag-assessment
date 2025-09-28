import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from src.config import RAW_DIR, DEFAULT_DATASET

RAW_DIR.mkdir(parents=True, exist_ok=True)

def download_dataset(dataset_name: str = DEFAULT_DATASET, split: str = "train", out_file: Path = None):
    out_file = out_file or (RAW_DIR / f"{dataset_name}_{split}.jsonl")
    ds = load_dataset(dataset_name, split=split)
    with open(out_file, "w", encoding="utf-8") as fout:
        for ex in tqdm(ds, desc=f"Writing {dataset_name}/{split}"):
            item = {
                "id": ex.get("id") or ex.get("example_id") or "",
                "title": ex.get("title") or "",
                "context": ex.get("context") or ex.get("article") or ex.get("passage") or "",
                "question": ex.get("question") or "",
                "answers": ex.get("answers") or ex.get("answers", {}),
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved dataset to {out_file}")

if __name__ == "__main__":
    download_dataset()
