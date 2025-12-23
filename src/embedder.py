import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"✓ Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def embed(self, texts: Union[str, List[str]], show_progress: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        return self.embed(query)[0]


if __name__ == "__main__":
    embedder = Embedder()
    
    test_texts = [
        "Weather conditions affect construction delays.",
        "Supply chain disruptions cause material shortages.",
        "Labor shortages impact project timelines."
    ]
    
    embeddings = embedder.embed(test_texts)
    print(f"\nGenerated embeddings shape: {embeddings.shape}")
    
    query = "What causes construction project delays?"
    query_emb = embedder.embed_query(query)
    
    similarities = np.dot(embeddings, query_emb)
    print(f"\nQuery: '{query}'")
    print("Similarities:")
    for text, sim in zip(test_texts, similarities):
        print(f"  {sim:.4f}: {text}")
