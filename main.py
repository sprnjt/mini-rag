#!/usr/bin/env python3

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag_pipeline import RAGPipeline, display_response


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mini-RAG: A simple Retrieval-Augmented Generation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --query "What factors affect construction project delays?"
    python main.py --interactive
    python main.py --query "Your question" --use-openrouter
    python main.py --query "Your question" --use-local-llm
    python main.py --query "Your question" --docs ./my_documents
        """
    )
    
    parser.add_argument("-q", "--query", type=str, help="Query to ask the RAG system")
    parser.add_argument("-i", "--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("-d", "--docs", type=str, default="documents", help="Path to documents directory")
    parser.add_argument("-k", "--top-k", type=int, default=3, help="Number of context chunks to retrieve")
    parser.add_argument("--use-local-llm", action="store_true", help="Use a local LLM")
    parser.add_argument("--llm-model", type=str, default=None, help="Custom LLM model name")
    parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size in characters")
    parser.add_argument("--use-openrouter", action="store_true", help="Use OpenRouter API for LLM")
    parser.add_argument("--openrouter-model", type=str, default="google/gemma-3n-e2b-it", help="OpenRouter model name")
    parser.add_argument("--openrouter-key", type=str, default=None, help="OpenRouter API key")
    
    return parser.parse_args()


def run_interactive(pipeline: RAGPipeline, top_k: int):
    print("\n" + "=" * 70)
    print("Mini-RAG Interactive Mode")
    print("=" * 70)
    print("Type your questions below. Commands:")
    print("  'quit' or 'exit' - Exit the program")
    print("  'help' - Show this help message")
    print("=" * 70 + "\n")
    
    while True:
        try:
            query = input("\n📝 Your question: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye! 👋")
                break
            
            if query.lower() == 'help':
                print("\nCommands:")
                print("  'quit' or 'exit' - Exit the program")
                print("  'help' - Show this help message")
                print("  Any other text - Ask a question")
                continue
            
            response = pipeline.ask(query, top_k=top_k)
            display_response(response)
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    args = parse_args()
    
    if not args.query and not args.interactive:
        print("Error: Please provide either --query or --interactive flag")
        print("Run with --help for usage information")
        sys.exit(1)
    
    if not os.path.isdir(args.docs):
        print(f"Error: Documents directory not found: {args.docs}")
        sys.exit(1)
    
    print("\n" + "🚀 Starting Mini-RAG Pipeline..." + "\n")
    
    try:
        pipeline = RAGPipeline(
            use_local_llm=args.use_local_llm,
            use_openrouter=args.use_openrouter,
            openrouter_api_key=args.openrouter_key,
            openrouter_model=args.openrouter_model,
            llm_model_name=args.llm_model
        )
        
        pipeline.index_documents(
            documents_dir=args.docs,
            chunk_size=args.chunk_size
        )
        
    except Exception as e:
        print(f"\n❌ Failed to initialize pipeline: {e}")
        sys.exit(1)
    
    if args.interactive:
        run_interactive(pipeline, args.top_k)
    else:
        try:
            response = pipeline.ask(args.query, top_k=args.top_k)
            display_response(response)
        except Exception as e:
            print(f"\n❌ Error processing query: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
