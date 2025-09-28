from sentence_transformers import CrossEncoder
from typing import List, Tuple

class CrossReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = None):
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, docs: List[str], top_k: int = 3) -> List[Tuple[str, float]]:
        pairs = [(query, doc) for doc in docs]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

