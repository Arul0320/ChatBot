from typing import List, Dict
from embedder import Embedder
from vectorstore_faiss import FaissVectorStore

class Retriever:
    def __init__(self, embedder: Embedder, vectorstore: FaissVectorStore):
        self.embedder = embedder
        self.vs = vectorstore

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        q_emb = self.embedder.embed([query])[0]
        results = self.vs.search(q_emb, top_k=top_k)
        return [{'score': r[0], **r[1]} for r in results]

    def get_context(self, query: str, top_k: int = 5, separator: str = "\n\n---\n\n") -> str:
        hits = self.retrieve(query, top_k=top_k)
        hits = sorted(hits, key=lambda x: x['score'], reverse=True)
        parts = []
        for h in hits:
            text = h.get('text') or h.get('chunk') or ''
            parts.append(f"(score: {h['score']:.3f})\n{text}")
        return separator.join(parts)

if __name__ == '__main__':
    print('Run retriever after indexing an index.')
