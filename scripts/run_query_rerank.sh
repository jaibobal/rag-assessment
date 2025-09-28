#!/usr/bin/env bash
set -e

source .venv/bin/activate

echo "Querying with Chroma + Cross-Encoder Reranker..."
python - <<'EOF'
from src.db.chroma_client import query_collection
from src.reranker.cross_rerank import CrossReranker

query = "Who was the first president of the United States?"
results = query_collection(query, top_k=10)  # fetch wider pool from Chroma
docs = results["documents"][0]

reranker = CrossReranker()
reranked = reranker.rerank(query, docs, top_k=3)

for i, (doc, score) in enumerate(reranked, 1):
    print(f"--- Reranked Result {i} (score={score:.4f}) ---")
    print(doc[:200], "...\n")
EOF