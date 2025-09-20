import torch
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# NEW: Import necessary libraries from transformers and langchain
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline

class DeepResearcherAgent:
    def __init__(self, embedding_model_name: str, index_path: str, llm_model_name: str = None):
        """
        Initializes the agent by loading the local vector store and a Hugging Face LLM.
        If no LLM model is specified or fails to load, falls back to a simple text generation.
        """
        print("Initializing the Deep Researcher Agent...")
        
        # 1. Load the local embedding model (no changes here)
        self.embedding_model = HuggingFaceEmbeddings(model_name=embedding_model_name)
        
        # 2. Load the local FAISS index (no changes here)
        print(f"Loading vector index from '{index_path}'...")
        self.vector_store = FAISS.load_local(index_path, self.embedding_model, allow_dangerous_deserialization=True)
        
        # 3. Initialize the local Hugging Face LLM with fallback
        if llm_model_name:
            print(f"Initializing local Hugging Face LLM '{llm_model_name}'...")
            try:
                self.llm = self._create_huggingface_pipeline(llm_model_name)
                self.use_fallback = False
            except Exception as e:
                print(f"Failed to load HuggingFace model: {e}")
                print("Falling back to simple text concatenation method...")
                self.llm = None
                self.use_fallback = True
        else:
            print("No LLM model specified. Using fallback method...")
            self.llm = None
            self.use_fallback = True
        
        # 4. Create the retrieval chain
        self.qa_chain = self._create_qa_chain()
        
        print("Agent initialized successfully.")

    def _create_huggingface_pipeline(self, model_id: str):
        """
        Loads a model and tokenizer from Hugging Face and creates a LangChain pipeline.
        Enhanced with better error handling and offline support.
        """
        try:
            # Try to load from cache first
            print("Attempting to load from local cache...")
            
            # Load the tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                local_files_only=False,  # Allow download if not cached
                trust_remote_code=True
            )
            
            # Load the model with better memory management
            print("Loading model...")
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else "cpu",
                local_files_only=False,  # Allow download if not cached
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )

            # Create a text-generation pipeline from the transformers library
            hf_pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,  # Reduced for stability
                do_sample=True,
                temperature=0.7,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id else tokenizer.pad_token_id
            )

            # Wrap the transformers pipeline in a LangChain pipeline
            return HuggingFacePipeline(pipeline=hf_pipeline)
            
        except Exception as e:
            print(f"Error loading model {model_id}: {e}")
            raise e

    def _create_qa_chain(self):
        """
        Creates the RetrievalQA chain with a custom prompt or fallback method.
        """
        if not self.use_fallback:
            # Original method with LLM
            prompt_template = """
            Use the following pieces of context to answer the question at the end. 
            If you don't know the answer from the context provided, just say that you don't know. 
            Do not try to make up an answer. Provide a detailed and coherent response based on the sources.

            Context: {context}

            Question: {question}

            Detailed Answer:
            """
            
            PROMPT = PromptTemplate(
                template=prompt_template, input_variables=["context", "question"]
            )

            retriever = self.vector_store.as_retriever(search_kwargs={'k': 3})
            
            chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": PROMPT}
            )
            return chain
        else:
            # Fallback method - return retriever only
            return self.vector_store.as_retriever(search_kwargs={'k': 5})

    def _fallback_answer_generation(self, question: str, retrieved_docs):
        """
        Fallback method for generating answers when LLM is not available.
        Uses simple text processing and concatenation.
        """
        if not retrieved_docs:
            return "No relevant information found in the knowledge base."
        
        # Combine the most relevant documents
        context_parts = []
        for i, doc in enumerate(retrieved_docs[:3]):  # Use top 3 documents
            content = doc.page_content.strip()
            if content:
                context_parts.append(f"Source {i+1}: {content}")
        
        if not context_parts:
            return "No relevant content found to answer your question."
        
        # Simple answer generation based on keyword matching and context
        combined_context = "\n\n".join(context_parts)
        
        answer = f"Based on the available information:\n\n{combined_context}\n\n"
        answer += "This information is directly extracted from the knowledge base. "
        answer += "For more sophisticated analysis, please ensure a language model is properly configured."
        
        return answer

    def _explain_reasoning(self, result, retrieved_docs=None):
        """
        Explains the reasoning steps by showing the sources used.
        """
        # Handle both LLM and fallback modes
        if self.use_fallback:
            source_docs = retrieved_docs if retrieved_docs else []
        else:
            source_docs = result.get('source_documents', []) if isinstance(result, dict) else []
            
        if not source_docs:
            return "No sources were found to answer this question."

        explanation = "### Reasoning Steps\n"
        explanation += "1. **Query Analysis**: The query was analyzed to identify key concepts.\n"
        explanation += "2. **Information Retrieval**: The following sources were retrieved from the knowledge base:\n"
        
        for i, doc in enumerate(source_docs):
            content_snippet = doc.page_content[:200].replace('\n', ' ') + "..."
            explanation += f"   - **Source {i+1}**: \"{content_snippet}\"\n"
            
        if self.use_fallback:
            explanation += "3. **Simple Synthesis**: Information was directly extracted and combined (fallback mode).\n"
        else:
            explanation += "3. **AI Synthesis**: The retrieved information was synthesized by the language model.\n"
            
        return explanation
        
    def query(self, question: str):
        """
        Handles a user query, performs retrieval and synthesis, and returns the result.
        Works with both LLM and fallback modes.
        """
        print(f"\nProcessing query: '{question}'")
        
        if self.use_fallback:
            # Fallback mode - direct retrieval and simple processing
            retrieved_docs = self.qa_chain.invoke(question)
            final_answer = self._fallback_answer_generation(question, retrieved_docs)
            reasoning_explanation = self._explain_reasoning(None, retrieved_docs)
        else:
            # Normal mode with LLM
            try:
                result = self.qa_chain.invoke(question)
                final_answer = result.get('result', "Sorry, I could not find an answer.")
                reasoning_explanation = self._explain_reasoning(result)
            except Exception as e:
                print(f"Error during query processing: {e}")
                print("Falling back to simple retrieval...")
                # Fallback during runtime
                retrieved_docs = self.vector_store.as_retriever(search_kwargs={'k': 5}).invoke(question)
                final_answer = self._fallback_answer_generation(question, retrieved_docs)
                reasoning_explanation = self._explain_reasoning(None, retrieved_docs)

        markdown_output = f"## Research Report\n\n"
        markdown_output += f"**Query**: {question}\n\n"
        markdown_output += f"### Synthesized Answer\n{final_answer}\n\n"
        markdown_output += "---\n\n"
        markdown_output += reasoning_explanation
        
        return markdown_output