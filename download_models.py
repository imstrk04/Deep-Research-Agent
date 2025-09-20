# file: download_models.py

"""
Script to manually download and cache Hugging Face models.
Run this script when you have a stable internet connection.
"""

import os
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# Models to download (in order of size - smallest first)
MODELS_TO_DOWNLOAD = [
    "distilgpt2",                    # ~82MB - Very small GPT-2 variant
    "microsoft/DialoGPT-small",      # ~117MB - Small conversational model  
    "gpt2",                          # ~548MB - Standard GPT-2
    "microsoft/DialoGPT-medium",     # ~345MB - Medium conversational model
    "google/gemma-2b-it",           # ~4.9GB - Your original choice (largest)
]

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # ~90MB - Sentence transformer

def download_model(model_name, model_type="causal"):
    """
    Download a specific model and tokenizer.
    """
    print(f"\n{'='*60}")
    print(f"Downloading: {model_name}")
    print(f"{'='*60}")
    
    try:
        if model_type == "causal":
            print("Downloading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            print("✅ Tokenizer downloaded successfully")
            
            print("Downloading model (this may take a while)...")
            model = AutoModelForCausalLM.from_pretrained(model_name)
            print("✅ Model downloaded successfully")
            
            # Test the model briefly
            print("Testing model...")
            inputs = tokenizer.encode("Hello", return_tensors="pt")
            with torch.no_grad():
                outputs = model.generate(inputs, max_length=10, pad_token_id=tokenizer.eos_token_id)
            print("✅ Model test successful")
            
        elif model_type == "embedding":
            print("Downloading embedding model...")
            model = SentenceTransformer(model_name)
            print("✅ Embedding model downloaded successfully")
            
            # Test embeddings
            print("Testing embeddings...")
            embedding = model.encode("Hello world")
            print(f"✅ Embedding test successful (dimension: {len(embedding)})")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to download {model_name}: {e}")
        return False

def check_disk_space():
    """
    Check available disk space.
    """
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        free_gb = free // (1024**3)
        print(f"💾 Available disk space: {free_gb} GB")
        
        if free_gb < 10:
            print("⚠️  Warning: Less than 10GB free space. Large models may fail to download.")
            return False
        return True
    except:
        print("ℹ️  Could not check disk space")
        return True

def main():
    """
    Main function to download models.
    """
    print("🚀 Hugging Face Model Downloader")
    print("=" * 50)
    print("This script will download and cache models for offline use.")
    print()
    
    # Check prerequisites
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
    except ImportError:
        print("❌ PyTorch not found. Please install: pip install torch")
        sys.exit(1)
    
    try:
        from transformers import __version__ as transformers_version
        print(f"✅ Transformers version: {transformers_version}")
    except ImportError:
        print("❌ Transformers not found. Please install: pip install transformers")
        sys.exit(1)
        
    # Check disk space
    if not check_disk_space():
        response = input("Continue anyway? (y/n): ").lower()
        if response not in ['y', 'yes']:
            sys.exit(0)
    
    print(f"\n📥 Will download {len(MODELS_TO_DOWNLOAD)} language models + 1 embedding model")
    print("Estimated total size: ~6-7 GB")
    print()
    
    # Ask for confirmation
    response = input("Proceed with download? (y/n): ").lower()
    if response not in ['y', 'yes']:
        print("Download cancelled.")
        sys.exit(0)
    
    # Download embedding model first (smallest and most important)
    print("\n🎯 Starting with embedding model (required for retrieval)...")
    success = download_model(EMBEDDING_MODEL, "embedding")
    if not success:
        print("❌ Failed to download embedding model. Cannot proceed.")
        sys.exit(1)
    
    # Download language models
    successful_downloads = []
    failed_downloads = []
    
    print("\n🤖 Downloading language models...")
    for model_name in MODELS_TO_DOWNLOAD:
        print(f"\nAttempting {model_name}...")
        if download_model(model_name, "causal"):
            successful_downloads.append(model_name)
            print(f"✅ Successfully cached: {model_name}")
        else:
            failed_downloads.append(model_name)
            print(f"❌ Failed to cache: {model_name}")
        
        # Ask if user wants to continue after each failure
        if failed_downloads and len(failed_downloads) > len(successful_downloads):
            response = input("\nMany downloads are failing. Continue? (y/n): ").lower()
            if response not in ['y', 'yes']:
                break
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 DOWNLOAD SUMMARY")
    print(f"{'='*60}")
    print(f"✅ Successful downloads: {len(successful_downloads)}")
    for model in successful_downloads:
        print(f"   • {model}")
    
    if failed_downloads:
        print(f"\n❌ Failed downloads: {len(failed_downloads)}")
        for model in failed_downloads:
            print(f"   • {model}")
    
    if successful_downloads:
        print(f"\n🎉 At least one model downloaded successfully!")
        print("You can now run the main.py script in offline mode.")
    else:
        print(f"\n😞 No models were downloaded successfully.")
        print("Please check your internet connection and try again.")
    
    print(f"\n{'='*60}")

if __name__ == "__main__":
    try:
        import torch
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Download interrupted by user.")
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        print("Please check your Python environment and try again.")