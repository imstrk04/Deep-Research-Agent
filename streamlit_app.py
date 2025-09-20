# file: streamlit_app.py

import streamlit as st
import os
import sys
from datetime import datetime
import traceback

# Add your modules to path if needed
sys.path.append('.')

# Import your existing modules
try:
    from data_processor import load_documents, chunk_documents, create_and_save_embeddings
    from agent import DeepResearcherAgent
except ImportError as e:
    st.error(f"Failed to import modules: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Deep Researcher Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: bold;
        margin: 0.25rem;
    }
    
    .status-online { background-color: #d4edda; color: #155724; }
    .status-offline { background-color: #f8d7da; color: #721c24; }
    .status-fallback { background-color: #fff3cd; color: #856404; }
    
    .example-question {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        margin: 0.25rem 0;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    
    .example-question:hover {
        background-color: #e9ecef;
        transform: translateY(-1px);
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
DATA_PATH = "data/"
INDEX_PATH = "embeddings/faiss_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Smaller models for better compatibility with free hosting
STREAMLIT_MODELS = [
    "microsoft/DialoGPT-small",
    "distilgpt2",
    "gpt2"
]

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_initialized" not in st.session_state:
    st.session_state.agent_initialized = False
if "agent_status" not in st.session_state:
    st.session_state.agent_status = {"initialized": False, "error": None}

@st.cache_resource
def setup_knowledge_base():
    """Setup knowledge base (cached)"""
    try:
        if os.path.exists(INDEX_PATH):
            return True
        else:
            with st.spinner("Setting up knowledge base... This may take a few minutes."):
                documents = load_documents(DATA_PATH)
                if not documents:
                    st.error("No documents found in data/ directory")
                    return False
                chunks = chunk_documents(documents)
                create_and_save_embeddings(chunks, EMBEDDING_MODEL, INDEX_PATH)
                return True
    except Exception as e:
        st.error(f"Failed to setup knowledge base: {e}")
        return False

@st.cache_resource
def initialize_agent():
    """Initialize the research agent (cached)"""
    try:
        if not setup_knowledge_base():
            return None, {"initialized": False, "error": "Knowledge base setup failed"}
        
        # Try models in order
        for model_name in STREAMLIT_MODELS:
            try:
                with st.spinner(f"Loading model {model_name}..."):
                    agent = DeepResearcherAgent(
                        embedding_model_name=EMBEDDING_MODEL,
                        index_path=INDEX_PATH,
                        llm_model_name=model_name
                    )
                
                status = {
                    "initialized": True,
                    "model_used": model_name,
                    "fallback_mode": getattr(agent, 'use_fallback', False),
                    "error": None,
                    "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                return agent, status
                
            except Exception as e:
                st.warning(f"Failed to load {model_name}: {str(e)[:100]}")
                continue
        
        # Try fallback mode
        try:
            with st.spinner("Trying fallback mode..."):
                agent = DeepResearcherAgent(
                    embedding_model_name=EMBEDDING_MODEL,
                    index_path=INDEX_PATH,
                    llm_model_name=None
                )
            
            status = {
                "initialized": True,
                "model_used": "Fallback Mode",
                "fallback_mode": True,
                "error": None,
                "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            return agent, status
            
        except Exception as e:
            status = {
                "initialized": False,
                "error": f"All initialization attempts failed: {e}",
                "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            return None, status
            
    except Exception as e:
        status = {
            "initialized": False,
            "error": str(e),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        return None, status

def get_example_questions():
    """Get example questions"""
    return [
        "When was AI formally established?",
        "What caused the first AI winter?",
        "What is the difference between AI, ML, and Deep Learning?",
        "Why was AlexNet significant in 2012?",
        "What are transformer architectures?",
        "How did machine learning gain prominence?",
        "What are the main applications of deep learning?",
        "Compare early AI approaches with modern machine learning"
    ]

def format_message_content(content):
    """Format message content for better display"""
    if isinstance(content, str):
        # Convert markdown-style formatting
        content = content.replace('### ', '#### ')  # Adjust heading levels for Streamlit
        content = content.replace('## ', '### ')
        return content
    return str(content)

# Main UI
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔍 Deep Researcher Agent</h1>
        <p>AI-powered research assistant with local knowledge base</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize agent
    if not st.session_state.agent_initialized:
        with st.spinner("Initializing Deep Researcher Agent..."):
            agent, status = initialize_agent()
            st.session_state.agent = agent
            st.session_state.agent_status = status
            st.session_state.agent_initialized = True

    # Sidebar
    with st.sidebar:
        st.header("🔧 System Status")
        
        # Status display
        status = st.session_state.agent_status
        if status.get("initialized", False):
            if status.get("fallback_mode", False):
                st.markdown('<span class="status-badge status-fallback">🟡 Ready (Fallback)</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="status-badge status-online">🟢 Ready</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-badge status-offline">🔴 Offline</span>', unsafe_allow_html=True)
        
        # Status details
        st.markdown("**Details:**")
        st.text(f"Model: {status.get('model_used', 'None')}")
        st.text(f"Mode: {'Fallback' if status.get('fallback_mode') else 'Full AI'}")
        if status.get('last_updated'):
            st.text(f"Updated: {status['last_updated']}")
        
        if status.get('error'):
            st.error(f"Error: {status['error']}")

        st.divider()
        
        # Example questions
        st.header("💡 Example Questions")
        examples = get_example_questions()
        
        for i, question in enumerate(examples):
            if st.button(question, key=f"example_{i}", use_container_width=True):
                st.session_state.current_question = question

        st.divider()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Main chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.header("💬 Research Chat")
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    # Format assistant responses with markdown
                    st.markdown(format_message_content(message["content"]))
                else:
                    st.write(message["content"])

        # Chat input
        if prompt := st.chat_input("Ask me about AI, ML, or Deep Learning..."):
            process_question(prompt)
        
        # Handle example question clicks
        if hasattr(st.session_state, 'current_question'):
            process_question(st.session_state.current_question)
            delattr(st.session_state, 'current_question')

    with col2:
        st.header("📊 Statistics")
        st.metric("Total Questions", len([m for m in st.session_state.messages if m["role"] == "user"]))
        st.metric("Responses Generated", len([m for m in st.session_state.messages if m["role"] == "assistant"]))

def process_question(question):
    """Process a user question"""
    if not question.strip():
        return
    
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    
    # Check if agent is ready
    if not st.session_state.agent_status.get("initialized", False):
        error_msg = "❌ **System Error:** The research agent is not properly initialized. Please refresh the page and try again."
        st.session_state.messages.append({"role": "assistant", "content": error_msg})
        st.rerun()
        return
    
    # Generate response
    with st.chat_message("user"):
        st.write(question)
    
    with st.chat_message("assistant"):
        with st.spinner("🔍 Researching your question..."):
            try:
                response = st.session_state.agent.query(question)
                formatted_response = format_message_content(response)
                st.markdown(formatted_response)
                
                # Add to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
                
            except Exception as e:
                error_msg = f"❌ **Error:** Sorry, I encountered an error while processing your question: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()