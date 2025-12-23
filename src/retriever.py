from typing import List, Tuple, Optional

from .chunker import Chunk, chunk_documents
from .embedder import Embedder
from .indexer import FAISSIndexer


class Retriever:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.embedder = Embedder(model_name)
        self.indexer = FAISSIndexer(embedding_dim=self.embedder.embedding_dim)
        self.is_indexed = False
    
    def build_index(self, documents_dir: str, chunk_size: int = 500, overlap: int = 50) -> None:
        chunks = chunk_documents(documents_dir, chunk_size, overlap)
        
        if not chunks:
            raise ValueError(f"No chunks found in {documents_dir}")
        
        print(f"Generating embeddings for {len(chunks)} chunks...")
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed(texts, show_progress=True)
        
        self.indexer.add(embeddings, chunks)
        self.is_indexed = True
        
        print(f"✓ Index built with {len(chunks)} chunks")
    
    def search(self, query: str, k: int = 5) -> List[Tuple[Chunk, float]]:
        if not self.is_indexed:
            raise RuntimeError("Index not built. Call build_index() first.")
        
        query_embedding = self.embedder.embed_query(query)
        
        results = self.indexer.search(query_embedding, k)
        
        return results
    
    def save_index(self, path: str) -> None:
        self.indexer.save(path)
    
    def load_index(self, path: str) -> None:
        self.indexer.load(path)
        self.is_indexed = True


def format_retrieved_context(results: List[Tuple[Chunk, float]]) -> str:
    context_parts = []
    
    for i, (chunk, score) in enumerate(results, 1):
        context_parts.append(
            f"[{i}] Source: {chunk.source_file} (Score: {score:.2f})\n"
            f"    {chunk.text}"
        )
    
    return "\n\n".join(context_parts)


if __name__ == "__main__":
    import sys
    
    docs_dir = sys.argv[1] if len(sys.argv) > 1 else "documents"
    
    retriever = Retriever()
    retriever.build_index(docs_dir)
    
    query = "What factors affect construction project delays?"
    print(f"\nQuery: {query}")
    print("-" * 60)
    
    results = retriever.search(query, k=3)
    print(format_retrieved_context(results))
