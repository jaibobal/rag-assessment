import json
from pathlib import Path
from tqdm import tqdm
from src.config import RAW_DIR, PROC_DIR, CHUNK_SIZE, CHUNK_OVERLAP

PROC_DIR.mkdir(parents=True, exist_ok=True)

def chunk_text(text: str, max_chars: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + max_chars, L)
        chunk = text[start:end].strip()
        chunks.append(chunk)
        if end == L:
            break
        start = end - overlap
    return chunks

def preprocess_file(in_file: Path, out_file: Path):
    out_file.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(in_file, "r", encoding="utf-8") as fin, open(out_file, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"Preprocessing {in_file.name}"):
            ex = json.loads(line)
            context = ex.get("context", "")
            chunks = chunk_text(context)
            for i, chunk in enumerate(chunks):
                doc = {
                    "doc_id": f"{ex.get('id','no-id')}_chunk{i}",
                    "text": chunk,
                    "source": ex.get("title",""),
                    "metadata": {
                        "orig_id": ex.get("id",""),
                        "question": ex.get("question",""),
                        "chunk_index": i
                    }
                }
                fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
                count += 1
    print(f"Wrote {count} documents to {out_file}")

if __name__ == "__main__":
    in_path = RAW_DIR / "squad_train.jsonl"
    out_path = PROC_DIR / "docs_squad_train.jsonl"
    preprocess_file(in_path, out_path)
