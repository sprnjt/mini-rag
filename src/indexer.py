import os
import pickle
import numpy as np
import faiss
from typing import List, Tuple, Optional

from .chunker import Chunk


class FAISSIndexer:
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.chunks: List[Chunk] = []
        
    def add(self, embeddings: np.ndarray, chunks: List[Chunk]) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks")
        
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        
        print(f"✓ Added {len(chunks)} vectors to index. Total: {self.index.ntotal}")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[Chunk, float]]:
        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1).astype(np.float32)
        )
        
        scores, indices = self.index.search(query, min(k, self.index.ntotal))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        
        print(f"✓ Index saved to {path}")
    
    def load(self, path: str) -> None:
        self.index = faiss.read_index(os.path.join(path, "index.faiss"))
        
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)
        
        print(f"✓ Index loaded from {path}. Total vectors: {self.index.ntotal}")
    
    @property
    def size(self) -> int:
        return self.index.ntotal


if __name__ == "__main__":
    indexer = FAISSIndexer(embedding_dim=384)
    
    dummy_chunks = [
        Chunk(text="Test chunk 1", source_file="test.txt", chunk_index=0),
        Chunk(text="Test chunk 2", source_file="test.txt", chunk_index=1),
    ]
    dummy_embeddings = np.random.randn(2, 384).astype(np.float32)
    dummy_embeddings = dummy_embeddings / np.linalg.norm(dummy_embeddings, axis=1, keepdims=True)
    
    indexer.add(dummy_embeddings, dummy_chunks)
    
    query = np.random.randn(384).astype(np.float32)
    query = query / np.linalg.norm(query)
    
    results = indexer.search(query, k=2)
    print(f"\nSearch results:")
    for chunk, score in results:
        print(f"  {score:.4f}: {chunk.text}")
