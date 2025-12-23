import os
from typing import List, Tuple, Optional
from abc import ABC, abstractmethod

from .chunker import Chunk


GROUNDED_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question based ONLY on the following context.
If the answer is not in the context, say "I cannot find this information in the provided documents."
Do not make up information or use knowledge outside of the provided context.

Context:
{context}

Question: {question}

Answer:"""


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        pass
    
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


class LocalLLMGenerator(BaseGenerator):
    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        device: str = "auto"
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        import torch
        
        print(f"Loading local LLM: {model_name}...")
        print("(This may take a few minutes on first run)")
        
        self.model_name = model_name
        
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        print(f"Using device: {device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device if device != "cpu" else None,
            low_cpu_mem_usage=True
        )
        
        if device == "cpu":
            self.model = self.model.to(device)
        
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=None if device != "cpu" else -1
        )
        
        print(f"✓ Model loaded successfully")
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        if hasattr(self.tokenizer, 'apply_chat_template'):
            messages = [{"role": "user", "content": prompt}]
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
        else:
            formatted_prompt = prompt
        
        outputs = self.pipe(
            formatted_prompt,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id,
            return_full_text=False
        )
        
        return outputs[0]['generated_text'].strip()


class SimpleGenerator(BaseGenerator):
    def __init__(self):
        print("✓ Using simple rule-based generator (no LLM required)")
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        if "Context:" in prompt and "Question:" in prompt:
            context_start = prompt.find("Context:") + len("Context:")
            context_end = prompt.find("Question:")
            context = prompt[context_start:context_end].strip()
            
            question_start = prompt.find("Question:") + len("Question:")
            answer_start = prompt.find("Answer:")
            question = prompt[question_start:answer_start].strip()
            
            return f"Based on the provided documents:\n\n{context[:1000]}..."
        
        return "I cannot process this request."


def create_generator(use_local_llm: bool = True, model_name: Optional[str] = None) -> BaseGenerator:
    if use_local_llm:
        model = model_name or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        try:
            return LocalLLMGenerator(model_name=model)
        except Exception as e:
            print(f"⚠ Failed to load local LLM: {e}")
            print("Falling back to simple generator...")
            return SimpleGenerator()
    else:
        return SimpleGenerator()


if __name__ == "__main__":
    generator = create_generator(use_local_llm=False)
    
    dummy_chunks = [
        (Chunk("Weather affects construction.", "weather.txt", 0), 0.9),
        (Chunk("Supply chains cause delays.", "supply.txt", 0), 0.8),
    ]
    
    answer = generator.generate_grounded_answer(
        "What causes construction delays?",
        dummy_chunks
    )
    
    print(f"\nGenerated Answer:\n{answer}")
