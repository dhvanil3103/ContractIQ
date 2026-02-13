# ContractIQ - Legal RAG Assistant ⚖️

A powerful local-first AI assistant for analyzing legal contracts using Retrieval-Augmented Generation (RAG) with Ollama.

## Features ✨

- 🔒 **100% Local** - All processing happens on your machine, no data leaves your system
- 📄 **PDF Support** - Upload and analyze legal contracts in PDF format
- 🧠 **Large Context Window** - Handles 10K+ token contracts with 16,384 token context
- 💾 **Persistent Storage** - Embeddings are stored locally, no need to re-index
- 📚 **Source Transparency** - See exact text snippets used to generate answers
- 💬 **Interactive Chat** - Natural conversation interface for contract analysis
- ⚡ **Optimized Chunking** - Legal-aware text splitting to keep clauses intact

## Prerequisites 📋

### 1. Install Ollama

**macOS/Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows:**
Download from [https://ollama.com/download](https://ollama.com/download)

### 2. Pull Required Models

```bash
# Pull the LLM model (choose one)
ollama pull llama3:8b
# OR
ollama pull mistral

# Pull the embedding model (required)
ollama pull nomic-embed-text
```

### 3. Python Requirements

- Python 3.9 or higher
- pip package manager

## Installation 🚀

### Step 1: Clone or Download the Project

```bash
# Create project directory
mkdir contractiq
cd contractiq

# Copy app.py and requirements.txt to this directory
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage 🎯

### 1. Start Ollama Service

Make sure Ollama is running. It typically starts automatically, but you can verify:

```bash
ollama list
```

You should see your pulled models listed.

### 2. Run ContractIQ

```bash
streamlit run app.py
```

This will automatically open your browser to `http://localhost:8501`

### 3. Upload and Process Contracts

1. Click **"Browse files"** in the sidebar
2. Select one or more PDF contracts
3. Click **"🔄 Process Documents"**
4. Wait for processing to complete

### 4. Ask Questions

Once processing is complete, use the chat interface to ask questions like:

- "What are the key obligations of the parties in this contract?"
- "What is the termination clause?"
- "Are there any confidentiality requirements?"
- "What are the payment terms?"
- "Summarize the main points of this contract"

### 5. View Sources

Click on **"📚 View Sources"** under any answer to see the exact text snippets from the contract that were used to generate the response.

## Project Structure 📁

```
contractiq/
├── app.py                 # Main application file
├── requirements.txt       # Python dependencies
├── chroma_db/            # Vector database (auto-created)
│   └── (embeddings)      # Stored embeddings
└── README.md             # This file
```

## Configuration ⚙️

You can modify these settings in `app.py`:

```python
LLM_MODEL = "llama3:8b"        # Or "mistral"
EMBEDDING_MODEL = "nomic-embed-text"
CONTEXT_WINDOW = 16384         # Context window size
CHUNK_SIZE = 1000              # Characters per chunk
CHUNK_OVERLAP = 200            # Overlap between chunks
```

## Technical Architecture 🏗️

### Components

1. **Frontend**: Streamlit provides an intuitive web interface
2. **LLM**: Ollama runs LLaMA 3 or Mistral locally for text generation
3. **Embeddings**: Nomic Embed Text converts text to vectors
4. **Vector DB**: ChromaDB stores and retrieves document embeddings
5. **Orchestration**: LangChain manages the RAG pipeline
6. **Parser**: PyPDF extracts text from PDF documents

### RAG Pipeline

```
PDF Upload → Text Extraction → Text Chunking → Embedding Generation
                                                        ↓
User Query → Query Embedding → Similarity Search → Context Retrieval
                                                        ↓
                                            LLM Generation → Answer + Sources
```

## Troubleshooting 🔧

### "Error initializing Ollama LLM"

**Solution**: Make sure Ollama is running and the model is pulled:
```bash
ollama pull llama3:8b
```

### "Error initializing embeddings"

**Solution**: Pull the embedding model:
```bash
ollama pull nomic-embed-text
```

### "Connection refused" errors

**Solution**: Ensure Ollama service is running:
```bash
# Check if Ollama is running
ps aux | grep ollama

# Restart Ollama if needed
ollama serve
```

### Slow processing

**Solution**: 
- Use a smaller model (mistral instead of llama3)
- Reduce CHUNK_SIZE in app.py
- Ensure you have sufficient RAM (8GB+ recommended)

### Memory issues

**Solution**:
- Close other applications
- Process fewer documents at once
- Use a smaller model

## Performance Tips 💡

1. **First-time processing** takes longer as documents are embedded
2. **Subsequent queries** are fast as embeddings are cached in `chroma_db/`
3. **Larger models** (llama3:8b) provide better accuracy but are slower
4. **Smaller models** (mistral) are faster but may be less accurate
5. Use **GPU acceleration** if available for significantly faster processing

## Privacy & Security 🔐

- All processing happens locally on your machine
- No data is sent to external servers
- Embeddings are stored locally in `chroma_db/`
- Perfect for sensitive legal documents

## Clearing the Database 🗑️

To start fresh:

1. Click **"🗑️ Clear Database"** in the sidebar, OR
2. Manually delete the `chroma_db/` folder

## System Requirements 💻

- **CPU**: Modern multi-core processor (4+ cores recommended)
- **RAM**: 8GB minimum, 16GB+ recommended
- **Storage**: 10GB+ free space (for models and embeddings)
- **OS**: Windows 10+, macOS 10.15+, or Linux

## Model Comparison 📊

| Model | Size | Speed | Accuracy | RAM Required |
|-------|------|-------|----------|--------------|
| llama3:8b | 4.7GB | Medium | High | 8GB+ |
| mistral | 4.1GB | Fast | Good | 6GB+ |

## License 📄

This project uses the following open-source technologies:
- LangChain (MIT License)
- Ollama (MIT License)
- ChromaDB (Apache 2.0)
- Streamlit (Apache 2.0)

## Support 💬

For issues or questions:
1. Check the Troubleshooting section above
2. Verify all prerequisites are installed correctly
3. Ensure models are properly pulled with `ollama list`

## Disclaimer ⚠️

This tool is designed to assist with contract analysis but should not replace professional legal advice. Always consult with a qualified attorney for legal matters.

---

**Built with ❤️ for legal professionals who value privacy and local-first AI**
