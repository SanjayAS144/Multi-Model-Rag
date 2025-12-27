import os
import sys
import streamlit as st
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import ssl
import nltk

def ensure_nltk_data():
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    
    required_packages = [
        'punkt_tab',
        'punkt',
        'averaged_perceptron_tagger',
        'averaged_perceptron_tagger_eng',
        'brown',
        'universal_tagset'
    ]
    
    for package in required_packages:
        try:
            nltk.data.find(f'tokenizers/{package}')
        except LookupError:
            try:
                nltk.data.find(f'taggers/{package}')
            except LookupError:
                try:
                    nltk.data.find(f'corpora/{package}')
                except LookupError:
                    nltk.download(package, quiet=True)

ensure_nltk_data()

from src.config import settings
from src.ingestion.document_processor import DocumentProcessor
from src.ingestion.vector_store import VectorStoreManager
from src.query.graph import RAGGraph


st.set_page_config(
    page_title="Multi-Modal RAG Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #1e3a5f;
        border-left: 4px solid #4a9eff;
        color: #ffffff;
    }
    .assistant-message {
        background-color: #2d1b3d;
        border-left: 4px solid #b794f6;
        color: #ffffff;
    }
    .message-label {
        font-weight: bold;
        margin-bottom: 0.5rem;
        color: #ffffff;
    }
    .stButton > button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStoreManager()
        st.session_state.vector_store.initialize()
    
    if "rag_graph" not in st.session_state:
        st.session_state.rag_graph = RAGGraph(st.session_state.vector_store)
    
    if "document_uploaded" not in st.session_state:
        st.session_state.document_uploaded = False
    
    if "current_document" not in st.session_state:
        st.session_state.current_document = None


def display_chat_message(role: str, content: str):
    if role == "user":
        st.markdown(f"""
        <div class="chat-message user-message">
            <div class="message-label">👤 You</div>
            <div>{content}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="chat-message assistant-message">
            <div class="message-label">🤖 Assistant</div>
            <div>{content}</div>
        </div>
        """, unsafe_allow_html=True)


def process_document(uploaded_file):
    temp_path = None
    try:
        temp_path = Path("temp_upload.pdf")
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        status_container = st.container()
        
        with status_container:
            st.info("🔄 Processing document... This may take a few minutes.")
            
            progress_area = st.empty()
            
            import io
            from contextlib import redirect_stdout
            
            processor = DocumentProcessor(st.session_state.vector_store)
            
            output_buffer = io.StringIO()
            with redirect_stdout(output_buffer):
                processor.process_document(str(temp_path))
            
            output = output_buffer.getvalue()
            
            with progress_area.container():
                st.text("📊 Processing Details:")
                st.code(output, language="text")
        
        if temp_path and temp_path.exists():
            temp_path.unlink()
        
        st.session_state.document_uploaded = True
        st.session_state.current_document = uploaded_file.name
        
        st.session_state.rag_graph = RAGGraph(st.session_state.vector_store)
        
        st.success(f"✅ Successfully processed: {uploaded_file.name}")
        
    except Exception as e:
        st.error(f"❌ Error processing document: {str(e)}")
        import traceback
        st.code(traceback.format_exc(), language="text")
        if temp_path and temp_path.exists():
            temp_path.unlink()


def clear_database():
    st.session_state.vector_store.clear()
    st.session_state.messages = []
    st.session_state.conversation_history = []
    st.session_state.document_uploaded = False
    st.session_state.current_document = None
    st.session_state.rag_graph = RAGGraph(st.session_state.vector_store)
    st.success("✅ Database cleared and session reset!")


def main():
    initialize_session_state()
    
    st.markdown('<div class="main-header">🤖 Multi-Modal RAG Chat</div>', unsafe_allow_html=True)
    st.markdown("*Ask questions about your documents - text, images, and tables!*")
    st.divider()
    
    with st.sidebar:
        st.header("📄 Document Management")
        
        with st.expander("📤 Upload Document", expanded=not st.session_state.document_uploaded):
            uploaded_file = st.file_uploader(
                "Choose a PDF file",
                type=["pdf"],
                help="Upload a PDF document with text, images, and tables"
            )
            
            if uploaded_file is not None:
                st.info(f"**Selected:** {uploaded_file.name}")
                
                if st.button("🚀 Process Document", type="primary"):
                    process_document(uploaded_file)
        
        st.divider()
        st.subheader("📊 Status")
        
        if st.session_state.current_document:
            st.success(f"**Active Document:**\n{st.session_state.current_document}")
        else:
            st.warning("No document loaded")
        
        st.divider()
        if st.button("🗑️ Clear Database & Reset", type="secondary"):
            clear_database()
        
        st.divider()
        st.subheader("⚙️ Settings")
        st.info(f"""
        **Model:** {settings.ollama_model if settings.llm_provider == 'ollama' else settings.gemini_model}  
        **Retrieval K:** {settings.retrieval_k}  
        **Max Retries:** {settings.max_generation_retries}
        """)
    
    if not st.session_state.document_uploaded:
        st.info("👈 Please upload a PDF document to get started!")
        
        st.markdown("### 📚 How to Use")
        st.markdown("""
        1. **Upload** a PDF document using the sidebar
        2. **Wait** for the document to be processed (includes AI summarization)
        3. **Ask** questions about the document content
        4. Get answers based on text, images, and tables in your document!
        """)
        
        st.markdown("### ✨ Features")
        st.markdown("""
        - 📝 Multi-modal content processing (text, images, tables)
        - 🔍 Intelligent retrieval with ChromaDB
        - ✅ Answer validation and quality checks
        - 🔄 Automatic retry with refinement
        - 💬 Conversation history support
        """)
    
    else:
        for message in st.session_state.messages:
            display_chat_message(message["role"], message["content"])
        
        if question := st.chat_input("Ask a question about your document..."):
            st.session_state.messages.append({"role": "user", "content": question})
            display_chat_message("user", question)
            
            with st.spinner("🤔 Thinking..."):
                try:
                    result = st.session_state.rag_graph.invoke(
                        question=question,
                        conversation_history=st.session_state.conversation_history
                    )
                    
                    answer = result.get("final_response", "I couldn't generate an answer.")
                    
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.conversation_history = result.get("messages", [])
                    
                    display_chat_message("assistant", answer)
                    
                    with st.expander("🔍 View Workflow Details"):
                        st.json({
                            "generation_attempts": result.get("generation_count", 0),
                            "retrieval_attempts": result.get("retrieval_count", 0),
                            "documents_retrieved": len(result.get("documents", [])),
                            "validation": str(result.get("validation")) if result.get("validation") else "N/A"
                        })
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")


if __name__ == "__main__":
    main()
