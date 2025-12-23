import os
import re
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    text: str
    source_file: str
    chunk_index: int
    
    def __str__(self) -> str:
        return f"[{self.source_file}:{self.chunk_index}] {self.text[:100]}..."


def split_into_sentences(text: str) -> List[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    sentences = split_into_sentences(text)
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence_length = len(sentence)
        
        if current_length + sentence_length > chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))
            
            if current_chunk and len(current_chunk[-1]) < overlap:
                current_chunk = [current_chunk[-1]]
                current_length = len(current_chunk[-1])
            else:
                current_chunk = []
                current_length = 0
        
        current_chunk.append(sentence)
        current_length += sentence_length + 1
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


def load_document(file_path: str) -> str:
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def chunk_documents(documents_dir: str, chunk_size: int = 500, overlap: int = 50) -> List[Chunk]:
    all_chunks = []
    
    for filename in os.listdir(documents_dir):
        if filename.endswith('.txt') or filename.endswith('.md'):
            file_path = os.path.join(documents_dir, filename)
            text = load_document(file_path)
            
            text_chunks = chunk_text(text, chunk_size, overlap)
            
            for i, chunk_text_content in enumerate(text_chunks):
                chunk = Chunk(
                    text=chunk_text_content,
                    source_file=filename,
                    chunk_index=i
                )
                all_chunks.append(chunk)
    
    print(f"✓ Loaded {len(all_chunks)} chunks from {documents_dir}")
    return all_chunks


if __name__ == "__main__":
    import sys
    docs_dir = sys.argv[1] if len(sys.argv) > 1 else "documents"
    chunks = chunk_documents(docs_dir)
    
    print(f"\nSample chunks:")
    for chunk in chunks[:3]:
        print(f"\n{chunk}")
