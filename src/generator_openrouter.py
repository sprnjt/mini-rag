import os
from typing import List, Tuple, Optional
from openai import OpenAI

from .chunker import Chunk


GROUNDED_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question based ONLY on the following context.
If the answer is not in the context, say "I cannot find this information in the provided documents."
Do not make up information or use knowledge outside of the provided context.

Context:
{context}

Question: {question}

Answer:"""


class OpenRouterGenerator:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "google/gemma-3n-e2b-it",
        site_url: str = "http://localhost",
        site_name: str = "Mini-RAG"
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.model = model
        self.site_url = site_url
        self.site_name = site_name
        
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key
        )
        
        print(f"✓ OpenRouter generator initialized with model: {model}")
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        try:
            completion = self.client.chat.completions.create(
                extra_headers={
                    "HTTP-Referer": self.site_url,
                    "X-Title": self.site_name,
                },
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=max_tokens,
                temperature=0.7
            )
            
            return completion.choices[0].message.content.strip()
            
        except Exception as e:
            error_msg = f"OpenRouter API error: {str(e)}"
            print(f"⚠ {error_msg}")
            return f"Error generating response: {error_msg}"
    
    def generate_grounded_answer(
        self,
        question: str,
        context_chunks: List[Tuple[Chunk, float]]
    ) -> str:
        context_parts = []
        for i, (chunk, score) in enumerate(context_chunks, 1):
            context_parts.append(f"[Document {i}: {chunk.source_file}]\n{chunk.text}")
        
        context = "\n\n".join(context_parts)
        
        prompt = GROUNDED_PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )
        
        return self.generate(prompt)


def create_openrouter_generator(
    api_key: Optional[str] = None,
    model: str = "google/gemma-3n-e2b-it"
) -> OpenRouterGenerator:
    return OpenRouterGenerator(api_key=api_key, model=model)


FREE_MODELS = [
    "google/gemma-3n-e2b-it",
    "meta-llama/llama-3.2-3b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
    "microsoft/phi-3-mini-128k-instruct:free",
]


if __name__ == "__main__":
    import sys
    
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("⚠ OPENROUTER_API_KEY not set. Set it with:")
        print("  $env:OPENROUTER_API_KEY = 'your-key-here'  # PowerShell")
        print("  export OPENROUTER_API_KEY='your-key-here'  # Bash")
        sys.exit(1)
    
    try:
        generator = OpenRouterGenerator(api_key=api_key)
        
        response = generator.generate("What is 2 + 2? Answer briefly.")
        print(f"\nTest response: {response}")
        
        dummy_chunks = [
            (Chunk("Indecimal provides home construction support.", "doc1.md", 0), 0.9),
            (Chunk("Package pricing: Essential ₹1,851/sqft.", "doc2.md", 0), 0.8),
        ]
        
        answer = generator.generate_grounded_answer(
            "What services does Indecimal provide?",
            dummy_chunks
        )
        
        print(f"\nGrounded answer:\n{answer}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
