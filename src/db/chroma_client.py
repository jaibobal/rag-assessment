import json
import chromadb
from chromadb.config import Settings
from pathlib import Path
from tqdm import tqdm
from src.config import CHROMA_DIR, PROC_DIR, EMBEDDING_MODEL
from src.embeddings.embedder import Embedder

def get_chroma_client():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client

def create_or_get_collection(name: str = "docs", embedding_model: str = EMBEDDING_MODEL):
    client = get_chroma_client()
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

def ingest_docs(jsonl_file: Path, collection_name: str = "docs", batch_size: int = 32):
    embedder = Embedder(EMBEDDING_MODEL)
    coll = create_or_get_collection(collection_name)
    ids, texts, metas = [], [], []

    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading docs"):
            doc = json.loads(line)
            ids.append(doc["doc_id"])
            texts.append(doc["text"])
            metas.append(doc["metadata"])

            if len(ids) >= batch_size:
                embs = embedder.embed(texts)
                coll.add(ids=ids, embeddings=embs.tolist(), documents=texts, metadatas=metas)
                ids, texts, metas = [], [], []

    if ids:  # leftover
        embs = embedder.embed(texts)
        coll.add(ids=ids, embeddings=embs.tolist(), documents=texts, metadatas=metas)

    print(f"Ingested documents into collection '{collection_name}'.")

def query_collection(query: str, top_k: int = 3, collection_name: str = "docs"):
    coll = create_or_get_collection(collection_name)
    results = coll.query(query_texts=[query], n_results=top_k)
    return results