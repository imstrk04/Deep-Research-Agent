# file: app.py

from flask import Flask, render_template, request, jsonify, session
import os
import sys
import traceback
from datetime import datetime
import uuid

# Import your existing modules
from data_processor import load_documents, chunk_documents, create_and_save_embeddings
from agent import DeepResearcherAgent

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'

# Configuration
DATA_PATH = "data/"
INDEX_PATH = "embeddings/faiss_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODELS = [
    "microsoft/DialoGPT-small",
    "distilgpt2", 
    "gpt2",
    "microsoft/DialoGPT-medium",
    "google/gemma-2b-it",
]

# Global agent instance
agent = None
agent_status = {
    'initialized': False,
    'model_used': None,
    'fallback_mode': False,
    'error_message': None,
    'last_updated': None
}

def initialize_agent():
    """Initialize the research agent with error handling."""
    global agent, agent_status
    
    try:
        print("Setting up knowledge base...")
        if not setup_knowledge_base():
            raise Exception("Failed to setup knowledge base")
        
        print("Initializing agent...")
        agent = try_initialize_agent_with_models()
        
        if agent:
            agent_status = {
                'initialized': True,
                'model_used': getattr(agent, 'model_name', 'Unknown'),
                'fallback_mode': getattr(agent, 'use_fallback', False),
                'error_message': None,
                'last_updated': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            print("Agent initialized successfully for web interface")
        else:
            raise Exception("Failed to initialize agent")
            
    except Exception as e:
        agent_status = {
            'initialized': False,
            'model_used': None,
            'fallback_mode': False,
            'error_message': str(e),
            'last_updated': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        print(f"Failed to initialize agent: {e}")

def setup_knowledge_base():
    """Setup knowledge base if needed."""
    if os.path.exists(INDEX_PATH):
        return True
    else:
        try:
            documents = load_documents(DATA_PATH)
            if not documents:
                return False
            chunks = chunk_documents(documents)
            create_and_save_embeddings(chunks, EMBEDDING_MODEL, INDEX_PATH)
            return True
        except Exception as e:
            print(f"Error setting up knowledge base: {e}")
            return False

def try_initialize_agent_with_models():
    """Try to initialize agent with different models."""
    for model_name in LLM_MODELS:
        try:
            test_agent = DeepResearcherAgent(
                embedding_model_name=EMBEDDING_MODEL,
                index_path=INDEX_PATH,
                llm_model_name=model_name
            )
            test_agent.model_name = model_name
            return test_agent
        except Exception as e:
            print(f"Failed with {model_name}: {e}")
            continue
    
    # Try fallback mode
    try:
        test_agent = DeepResearcherAgent(
            embedding_model_name=EMBEDDING_MODEL,
            index_path=INDEX_PATH,
            llm_model_name=None
        )
        test_agent.model_name = "Fallback Mode"
        return test_agent
    except Exception as e:
        print(f"Even fallback failed: {e}")
        return None

# Routes
@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')

@app.route('/api/status')
def api_status():
    """Get system status."""
    return jsonify(agent_status)

@app.route('/api/query', methods=['POST'])
def api_query():
    """Handle research queries."""
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({
                'success': False,
                'error': 'Please provide a question'
            }), 400
        
        if not agent or not agent_status['initialized']:
            return jsonify({
                'success': False,
                'error': 'Research agent is not initialized. Please check system status.'
            }), 500
        
        # Generate session ID if not exists
        if 'session_id' not in session:
            session['session_id'] = str(uuid.uuid4())
        
        print(f"Processing query from session {session['session_id']}: {question}")
        
        # Query the agent
        result = agent.query(question)
        
        return jsonify({
            'success': True,
            'question': question,
            'answer': result,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'session_id': session['session_id']
        })
        
    except Exception as e:
        print(f"Error processing query: {e}")
        print(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': f'An error occurred while processing your question: {str(e)}'
        }), 500

@app.route('/api/examples')
def api_examples():
    """Get example questions."""
    examples = [
        "When was AI formally established?",
        "What caused the first AI winter?", 
        "What is the difference between AI, ML, and Deep Learning?",
        "Why was AlexNet significant in 2012?",
        "What are transformer architectures?",
        "How did machine learning gain prominence?",
        "What are the main applications of deep learning?",
        "Compare early AI approaches with modern machine learning"
    ]
    return jsonify(examples)

if __name__ == '__main__':
    print("Starting Deep Researcher Agent Web Interface...")
    print("Initializing system...")
    initialize_agent()
    
    if agent_status['initialized']:
        print(f"✅ System ready! Agent using: {agent_status['model_used']}")
        if agent_status['fallback_mode']:
            print("⚠️  Running in fallback mode (limited functionality)")
    else:
        print(f"❌ System not fully initialized: {agent_status['error_message']}")
        print("The web interface will still start, but queries may not work properly.")
    
    print("\n🌐 Starting web server...")
    print("Open your browser to: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000)