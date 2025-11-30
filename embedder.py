from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List

class Embedder:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        """Return numpy array of shape (len(texts), dim)"""
        embs = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return embs

if __name__ == '__main__':
    e = Embedder()
    print('Embedding example...')
    print(e.embed(['This is a test', 'Another sentence']).shape)
