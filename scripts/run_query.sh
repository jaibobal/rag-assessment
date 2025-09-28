#!/usr/bin/env bash
set -e

source .venv/bin/activate

echo "Querying Chroma with sample question..."
python - <<'EOF'
from src.db.chroma_client import query_collection

results = query_collection("Who was the first president of the United States?", top_k=3)
for i, doc in enumerate(results["documents"][0]):
    print(f"--- Result {i+1} ---")
    print(doc[:200], "...\n")
EOF
