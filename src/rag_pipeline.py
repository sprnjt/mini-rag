import time
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass

from .chunker import Chunk
from .retriever import Retriever, format_retrieved_context
from .generator import BaseGenerator, create_generator


@dataclass
class RAGResponse:
    query: str
    retrieved_chunks: List[Tuple[Chunk, float]]
    answer: str
    retrieval_time_ms: float
    generation_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "retrieved_chunks": [
                {
                    "text": chunk.text,
                    "source": chunk.source_file,
                    "chunk_index": chunk.chunk_index,
                    "score": score
                }
                for chunk, score in self.retrieved_chunks
            ],
            "answer": self.answer,
            "retrieval_time_ms": self.retrieval_time_ms,
            "generation_time_ms": self.generation_time_ms
        }


class RAGPipeline:
    def __init__(
        self,
        use_local_llm: bool = False,
        use_openrouter: bool = False,
        openrouter_api_key: Optional[str] = None,
        openrouter_model: str = "google/gemma-3n-e2b-it",
        llm_model_name: Optional[str] = None,
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        print("=" * 60)
        print("Initializing RAG Pipeline")
        print("=" * 60)
        
        self.retriever = Retriever(model_name=embedding_model)
        
        if use_openrouter:
            from .generator_openrouter import OpenRouterGenerator
            self.generator = OpenRouterGenerator(
                api_key=openrouter_api_key,
                model=openrouter_model
            )
        else:
            self.generator = create_generator(
                use_local_llm=use_local_llm,
                model_name=llm_model_name
            )
        
        self.is_ready = False
        print("=" * 60)
    
    def index_documents(
        self,
        documents_dir: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> None:
        print(f"\nIndexing documents from: {documents_dir}")
        self.retriever.build_index(documents_dir, chunk_size, overlap)
        self.is_ready = True
        print("✓ Documents indexed and ready for queries\n")
    
    def ask(self, query: str, top_k: int = 3) -> RAGResponse:
        if not self.is_ready:
            raise RuntimeError("Pipeline not ready. Call index_documents() first.")
        
        retrieval_start = time.time()
        retrieved_chunks = self.retriever.search(query, k=top_k)
        retrieval_time = (time.time() - retrieval_start) * 1000
        
        generation_start = time.time()
        answer = self.generator.generate_grounded_answer(query, retrieved_chunks)
        generation_time = (time.time() - generation_start) * 1000
        
        return RAGResponse(
            query=query,
            retrieved_chunks=retrieved_chunks,
            answer=answer,
            retrieval_time_ms=retrieval_time,
            generation_time_ms=generation_time
        )
    
    def save_index(self, path: str) -> None:
        self.retriever.save_index(path)
    
    def load_index(self, path: str) -> None:
        self.retriever.load_index(path)
        self.is_ready = True


def display_response(response: RAGResponse) -> None:
    print("\n" + "=" * 70)
    print(f"QUERY: {response.query}")
    print("=" * 70)
    
    print(f"\nRETRIEVED CONTEXT (Top {len(response.retrieved_chunks)} chunks):")
    print("-" * 70)
    
    for i, (chunk, score) in enumerate(response.retrieved_chunks, 1):
        print(f"\n[{i}] Source: {chunk.source_file} (Score: {score:.2f})")
        text_preview = chunk.text[:300] + "..." if len(chunk.text) > 300 else chunk.text
        print(f"    {text_preview}")
    
    print("\n" + "=" * 70)
    print("GENERATED ANSWER:")
    print("=" * 70)
    print(f"\n{response.answer}")
    
    print("\n" + "-" * 70)
    print(f"⏱ Retrieval: {response.retrieval_time_ms:.1f}ms | "
          f"Generation: {response.generation_time_ms:.1f}ms")
    print("-" * 70)


if __name__ == "__main__":
    pipeline = RAGPipeline(use_local_llm=False)
    pipeline.index_documents("documents")
    
    response = pipeline.ask("What factors affect construction project delays?")
    display_response(response)
