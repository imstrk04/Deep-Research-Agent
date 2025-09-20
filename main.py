# file: main.py

import os
import sys
from data_processor import load_documents, chunk_documents, create_and_save_embeddings
from agent import DeepResearcherAgent

# --- Configuration ---
DATA_PATH = "data/"
INDEX_PATH = "embeddings/faiss_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Multiple LLM options in order of preference (smaller models first for better compatibility)
LLM_MODELS = [
    "microsoft/DialoGPT-small",      # Very small, good for testing
    "distilgpt2",                    # Small GPT-2 variant
    "gpt2",                          # Standard GPT-2
    "microsoft/DialoGPT-medium",     # Medium size
    "google/gemma-2b-it",           # Your original choice
]

def test_internet_connection():
    """
    Simple test to check if we can reach Hugging Face Hub.
    """
    try:
        import urllib.request
        urllib.request.urlopen('https://huggingface.co', timeout=10)
        return True
    except:
        return False

def setup_knowledge_base():
    """
    Checks if the vector index exists. If not, it creates it.
    """
    if os.path.exists(INDEX_PATH):
        print("Vector index already exists. Skipping creation.")
        return True
    else:
        print("Vector index not found. Starting creation process...")
        documents = load_documents(DATA_PATH)
        if not documents:
            print("No documents found. Please add files to the 'data' directory.")
            return False
        
        chunks = chunk_documents(documents)
        try:
            create_and_save_embeddings(chunks, EMBEDDING_MODEL, INDEX_PATH)
            return True
        except Exception as e:
            print(f"Error creating embeddings: {e}")
            return False

def try_initialize_agent_with_models():
    """
    Try to initialize the agent with different models, starting with smaller ones.
    """
    print("Testing internet connection...")
    has_internet = test_internet_connection()
    
    if not has_internet:
        print("⚠️  No internet connection detected. Will try offline mode or fallback.")
        print("If you haven't downloaded models before, this might not work.")
        print()
    
    # Try each model in order
    for i, model_name in enumerate(LLM_MODELS):
        print(f"Attempting to initialize with model {i+1}/{len(LLM_MODELS)}: {model_name}")
        try:
            agent = DeepResearcherAgent(
                embedding_model_name=EMBEDDING_MODEL,
                index_path=INDEX_PATH,
                llm_model_name=model_name
            )
            print(f"✅ Successfully initialized with {model_name}")
            return agent
        except Exception as e:
            print(f"❌ Failed with {model_name}: {str(e)[:100]}...")
            continue
    
    # If all models fail, try fallback mode
    print("\n🔄 All language models failed. Trying fallback mode...")
    try:
        agent = DeepResearcherAgent(
            embedding_model_name=EMBEDDING_MODEL,
            index_path=INDEX_PATH,
            llm_model_name=None  # This triggers fallback mode
        )
        print("✅ Successfully initialized in fallback mode (no LLM)")
        print("📝 Note: Responses will be simpler without a language model")
        return agent
    except Exception as e:
        print(f"❌ Even fallback mode failed: {e}")
        return None

def download_model_instructions():
    """
    Provides instructions for manually downloading models.
    """
    print("\n" + "="*60)
    print("📥 MANUAL MODEL DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print("If you have internet issues, you can manually download models:")
    print()
    print("1. Install huggingface_hub:")
    print("   pip install huggingface_hub")
    print()
    print("2. Download a small model (run in Python):")
    print("   from huggingface_hub import snapshot_download")
    print("   snapshot_download(repo_id='distilgpt2')")
    print()
    print("3. Or use the CLI:")
    print("   huggingface-cli download distilgpt2")
    print()
    print("4. Then restart this program")
    print("="*60)

def interactive_mode(agent):
    """
    Interactive query interface with enhanced features.
    """
    print("\n" + "="*50)
    print("🔍 DEEP RESEARCHER AGENT - INTERACTIVE MODE")
    print("="*50)
    print("Commands:")
    print("  • Type any question to search the knowledge base")
    print("  • Type 'help' for more commands")
    print("  • Type 'exit' or 'quit' to end the session")
    print("  • Type 'status' to see system information")
    print()
    
    while True:
        try:
            question = input("🤔 Your Question > ").strip()
            
            if question.lower() in ['exit', 'quit']:
                print("👋 Goodbye!")
                break
            elif question.lower() == 'help':
                print("\n📖 Available Commands:")
                print("  • Any question - Search and analyze knowledge base")
                print("  • 'status' - Show system status")
                print("  • 'clear' - Clear screen")
                print("  • 'exit' or 'quit' - Exit program")
                continue
            elif question.lower() == 'status':
                print(f"\n📊 System Status:")
                print(f"  • Embedding Model: {EMBEDDING_MODEL}")
                print(f"  • Index Path: {INDEX_PATH}")
                print(f"  • Fallback Mode: {'Yes' if agent.use_fallback else 'No'}")
                print(f"  • Internet: {'Available' if test_internet_connection() else 'Not Available'}")
                continue
            elif question.lower() == 'clear':
                os.system('cls' if os.name == 'nt' else 'clear')
                continue
            elif not question:
                continue
            
            print(f"\n🔍 Searching for: '{question}'")
            print("-" * 50)
            
            report = agent.query(question)
            print(report)
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error processing query: {e}")
            print("Please try again or type 'exit' to quit.")

def main():
    """
    Main function to set up and run the research agent.
    """
    print("🚀 Starting Deep Researcher Agent")
    print("=" * 50)
    
    # Check if knowledge base exists or can be created
    print("📚 Setting up knowledge base...")
    if not setup_knowledge_base():
        print("\n❌ Failed to set up knowledge base. Please check:")
        print("  1. The 'data' directory exists and contains documents")
        print("  2. You have write permissions in the current directory")
        print("  3. Required packages are installed: langchain, sentence-transformers")
        return
    
    print("\n🤖 Initializing AI agent...")
    agent = try_initialize_agent_with_models()
    
    if not agent:
        print("\n💥 Failed to initialize any configuration.")
        print("\nTroubleshooting options:")
        print("1. Check your internet connection")
        print("2. Try downloading models manually (see instructions below)")
        print("3. Check that you have enough RAM/VRAM")
        print("4. Install missing packages: pip install transformers torch accelerate")
        
        download_model_instructions()
        
        # Ask if user wants to try fallback mode anyway
        try:
            response = input("\nWould you like to try fallback mode anyway? (y/n): ").lower()
            if response in ['y', 'yes']:
                print("Attempting emergency fallback...")
                # This might work if at least embeddings work
                agent = DeepResearcherAgent(EMBEDDING_MODEL, INDEX_PATH, None)
        except:
            pass
    
    if agent:
        interactive_mode(agent)
    else:
        print("\n😞 Unable to start the agent. Please check the troubleshooting steps above.")

if __name__ == "__main__":
    main()