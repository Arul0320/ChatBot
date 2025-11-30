import faiss
import numpy as np
from typing import List, Dict, Any, Tuple

class FaissVectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # inner product; we'll normalize vectors for cosine
        self.metadatas: List[Dict[str, Any]] = []

    def add(self, vectors: np.ndarray, metadatas: List[Dict[str, Any]]):
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        # Normalize vectors for cosine similarity (IP on normalized vectors)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        vectors = vectors / norms
        self.index.add(vectors.astype('float32'))
        self.metadatas.extend(metadatas)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[float, Dict[str, Any]]]:
        v = query_vector.astype('float32')
        if v.ndim == 1:
            v = v.reshape(1, -1)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-10)
        D, I = self.index.search(v, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metadatas):
                continue
            results.append((float(score), self.metadatas[idx]))
        return results

    def save(self, index_path: str, meta_path: str):
        faiss.write_index(self.index, index_path)
        import json
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadatas, f, ensure_ascii=False, indent=2)

    def load(self, index_path: str, meta_path: str):
        self.index = faiss.read_index(index_path)
        import json
        with open(meta_path, 'r', encoding='utf-8') as f:
            self.metadatas = json.load(f)

if __name__ == '__main__':
    import numpy as np
    vs = FaissVectorStore(dim=384)
    dummy = np.random.rand(3, 384).astype('float32')
    vs.add(dummy, [{'text': 'a'}, {'text': 'b'}, {'text': 'c'}])
    q = np.random.rand(384).astype('float32')
    print(vs.search(q, top_k=2))
