"""
ContractIQ - Legal RAG Assistant using Ollama
A local-first AI assistant for analyzing legal contracts using RAG architecture.
"""

import streamlit as st
import os
from pathlib import Path
from typing import List, Dict, Any
import hashlib

# LangChain imports
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import Document
from langchain.prompts import PromptTemplate

# PDF processing
from pypdf import PdfReader

# Configuration
CHROMA_DB_DIR = "chroma_db"
LLM_MODEL = "llama3.1:8b"  # or "mistral"
EMBEDDING_MODEL = "nomic-embed-text:v1.5"
CONTEXT_WINDOW = 16384  # Large context for legal documents
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


class StreamHandler(BaseCallbackHandler):
    """Custom callback handler for streaming responses to Streamlit."""
    
    def __init__(self, container):
        self.container = container
        self.text = ""
    
    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.text)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()


def get_file_hash(file) -> str:
    """Generate a hash for uploaded file to track processed documents."""
    file.seek(0)
    file_hash = hashlib.md5(file.read()).hexdigest()
    file.seek(0)
    return file_hash


def extract_text_from_pdf(pdf_file) -> str:
    """Extract text content from uploaded PDF file."""
    try:
        pdf_reader = PdfReader(pdf_file)
        text = ""
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n--- Page {page_num + 1} ---\n{page_text}"
        return text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {str(e)}")
        return ""


def create_text_chunks(text: str, source_name: str) -> List[Document]:
    """
    Split text into chunks optimized for legal documents.
    Uses RecursiveCharacterTextSplitter to keep legal clauses intact.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False
    )
    
    chunks = text_splitter.split_text(text)
    
    # Create Document objects with metadata
    documents = [
        Document(
            page_content=chunk,
            metadata={
                "source": source_name,
                "chunk_id": i
            }
        )
        for i, chunk in enumerate(chunks)
    ]
    
    return documents


def initialize_ollama_llm():
    """Initialize Ollama LLM with extended context window."""
    try:
        llm = Ollama(
            model=LLM_MODEL,
            temperature=0.1,  # Lower temperature for more factual legal responses
            num_ctx=CONTEXT_WINDOW,  # Extended context for large contracts
            callbacks=[StreamingStdOutCallbackHandler()]
        )
        return llm
    except Exception as e:
        st.error(f"Error initializing Ollama LLM: {str(e)}")
        st.info("Make sure Ollama is running and the model is pulled: `ollama pull llama3:8b`")
        return None


def initialize_embeddings():
    """Initialize Ollama embeddings."""
    try:
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL
        )
        return embeddings
    except Exception as e:
        st.error(f"Error initializing embeddings: {str(e)}")
        st.info("Make sure Ollama is running and the embedding model is pulled: `ollama pull nomic-embed-text`")
        return None


def create_vectorstore(documents: List[Document], embeddings):
    """Create or update ChromaDB vectorstore with new documents."""
    try:
        # Create chroma_db directory if it doesn't exist
        Path(CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)
        
        # Check if vectorstore already exists
        if st.session_state.vectorstore is None:
            # Try to load existing vectorstore
            if os.path.exists(CHROMA_DB_DIR) and os.listdir(CHROMA_DB_DIR):
                vectorstore = Chroma(
                    persist_directory=CHROMA_DB_DIR,
                    embedding_function=embeddings
                )
                # Add new documents
                vectorstore.add_documents(documents)
            else:
                # Create new vectorstore
                vectorstore = Chroma.from_documents(
                    documents=documents,
                    embedding=embeddings,
                    persist_directory=CHROMA_DB_DIR
                )
        else:
            # Add to existing vectorstore in session
            vectorstore = st.session_state.vectorstore
            vectorstore.add_documents(documents)
        
        return vectorstore
    
    except Exception as e:
        st.error(f"Error creating vectorstore: {str(e)}")
        return None


def create_qa_chain(vectorstore, llm):
    """Create RetrievalQA chain with legal-specific system prompt."""
    try:
        # Legal-specific system prompt
        template = """You are a specialized legal AI assistant for contract analysis.

Role: Analyze legal contracts with precision and cite sources accurately.

Guidelines:
1. Base answers ONLY on the provided contract text
2. Quote relevant sections verbatim when possible
3. If info isn't in the contract, say: "This information is not present in the contract"
4. Identify risks, obligations, and important terms
5. Use clear, professional legal language

Contract Text:
{context}

User Question: {question}

Your Analysis:"""

        PROMPT = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT},  # ← KEY CHANGE
            verbose=False
        )
        return qa_chain
    except Exception as e:
        st.error(f"Error creating QA chain: {str(e)}")
        return None


def format_sources(source_documents: List[Document]) -> str:
    """Format source documents for display."""
    if not source_documents:
        return "No sources found."
    
    formatted_sources = []
    for i, doc in enumerate(source_documents, 1):
        source = doc.metadata.get("source", "Unknown")
        chunk_id = doc.metadata.get("chunk_id", "N/A")
        content = doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content
        
        formatted_sources.append(
            f"**Source {i}** (File: {source}, Chunk: {chunk_id})\n```\n{content}\n```"
        )
    
    return "\n\n".join(formatted_sources)


def main():
    """Main application function."""
    
    # Page configuration
    st.set_page_config(
        page_title="ContractIQ - Legal RAG Assistant",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Header
    st.title("⚖️ ContractIQ - Legal RAG Assistant")
    st.markdown("*Analyze legal contracts with AI-powered insights using local Ollama models*")
    
    # Sidebar for document upload
    with st.sidebar:
        st.header("📄 Document Management")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload PDF Contracts",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF contracts for analysis"
        )
        
        # Process button
        if st.button("🔄 Process Documents", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF file.")
            else:
                with st.spinner("Processing documents..."):
                    # Initialize components
                    embeddings = initialize_embeddings()
                    llm = initialize_ollama_llm()
                    
                    if embeddings is None or llm is None:
                        st.error("Failed to initialize Ollama. Please check your setup.")
                        st.stop()
                    
                    all_documents = []
                    new_files_processed = 0
                    
                    # Process each uploaded file
                    for uploaded_file in uploaded_files:
                        file_hash = get_file_hash(uploaded_file)
                        
                        # Skip if already processed
                        if file_hash in st.session_state.processed_files:
                            st.info(f"📋 {uploaded_file.name} already processed (skipping)")
                            continue
                        
                        # Extract text from PDF
                        text = extract_text_from_pdf(uploaded_file)
                        
                        if text:
                            # Create chunks
                            documents = create_text_chunks(text, uploaded_file.name)
                            all_documents.extend(documents)
                            st.session_state.processed_files.add(file_hash)
                            new_files_processed += 1
                            st.success(f"✅ {uploaded_file.name} processed ({len(documents)} chunks)")
                        else:
                            st.error(f"❌ Failed to extract text from {uploaded_file.name}")
                    
                    # Create/update vectorstore if new documents were processed
                    if all_documents:
                        vectorstore = create_vectorstore(all_documents, embeddings)
                        
                        if vectorstore:
                            st.session_state.vectorstore = vectorstore
                            
                            # Create QA chain
                            qa_chain = create_qa_chain(vectorstore, llm)
                            st.session_state.qa_chain = qa_chain
                            
                            st.success(f"🎉 Successfully processed {new_files_processed} new document(s)!")
                            st.info(f"📊 Total chunks in database: {vectorstore._collection.count()}")
                        else:
                            st.error("Failed to create vectorstore.")
                    elif new_files_processed == 0:
                        st.info("No new documents to process.")
        
        # Divider
        st.divider()
        
        # Statistics
        st.subheader("📊 Database Stats")
        if st.session_state.vectorstore:
            try:
                total_chunks = st.session_state.vectorstore._collection.count()
                st.metric("Total Chunks", total_chunks)
                st.metric("Processed Files", len(st.session_state.processed_files))
            except:
                st.info("Statistics unavailable")
        else:
            st.info("No documents processed yet")
        
        st.divider()
        
        # Clear database option
        if st.button("🗑️ Clear Database", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.qa_chain = None
            st.session_state.processed_files = set()
            st.session_state.messages = []
            st.success("Database cleared!")
            st.rerun()
        
        # System info
        st.divider()
        st.caption(f"**LLM Model:** {LLM_MODEL}")
        st.caption(f"**Embedding Model:** {EMBEDDING_MODEL}")
        st.caption(f"**Context Window:** {CONTEXT_WINDOW:,} tokens")
        st.caption(f"**Chunk Size:** {CHUNK_SIZE} chars")
    
    # Main chat interface
    if st.session_state.qa_chain is None:
        st.info("👈 Please upload and process PDF documents using the sidebar to get started.")
        
        # Show example questions
        st.subheader("📝 Example Questions You Can Ask:")
        st.markdown("""
        - What are the key obligations of the parties in this contract?
        - What is the termination clause?
        - Are there any confidentiality requirements?
        - What are the payment terms?
        - What is the liability limitation?
        - Summarize the main points of this contract
        """)
    else:
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message:
                    with st.expander("📚 View Sources"):
                        st.markdown(message["sources"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your contract..."):
            # Add user message to chat
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                response_container = st.empty()
                sources_container = st.expander("📚 View Sources")
                
                with st.spinner("Analyzing contract..."):
                    try:
                        # Get response from QA chain
                        result = st.session_state.qa_chain({"query": prompt})
                        
                        answer = result["result"]
                        source_docs = result.get("source_documents", [])
                        
                        # Display answer
                        response_container.markdown(answer)
                        
                        # Format and display sources
                        formatted_sources = format_sources(source_docs)
                        with sources_container:
                            st.markdown(formatted_sources)
                        
                        # Add to chat history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": formatted_sources
                        })
                    
                    except Exception as e:
                        error_msg = f"Error generating response: {str(e)}"
                        response_container.error(error_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": error_msg
                        })


if __name__ == "__main__":
    main()
