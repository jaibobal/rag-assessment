set -e

# activate venv if needed
source .venv/bin/activate

echo "Ingesting SQuAD docs into Chroma..."
python - <<'EOF'
from pathlib import Path
from src.db.chroma_client import ingest_docs

jsonl_file = Path("data/processed/docs_squad_train.jsonl")
ingest_docs(jsonl_file)
EOF
