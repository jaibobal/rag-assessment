#!/usr/bin/env bash
set -e

source .venv/bin/activate

echo "Running full RAG pipeline with Ollama..."
python - <<'EOF'
from src.db.chroma_client import query_collection
from src.reranker.cross_rerank import CrossReranker
from src.generator.generator import OllamaGenerator

query = "Who was the first president of the United States?"

# Step 1: Retrieve from Chroma
results = query_collection(query, top_k=10)
docs = results["documents"][0]

# Step 2: Rerank with cross-encoder
reranker = CrossReranker()
reranked = reranker.rerank(query, docs, top_k=3)
top_docs = [doc for doc, _ in reranked]

# Step 3: Generate with Ollama
gen = OllamaGenerator(model="llama3")
answer = gen.generate(query, top_docs)

print("\n=== FINAL ANSWER ===")
print(answer)
EOF
