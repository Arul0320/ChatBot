# RAG Document Chatbot

An end-to-end RAG demo: upload PDFs, index them with sentence-transformers + FAISS, and answer questions using an LLM.

## Run Locally

1. Create virtual env:

```bash
python -m venv venv
source venv/bin/activate  # mac/linux
venv\\Scripts\\activate  # windows
```

2. Install requirements:

```bash
pip install -r requirements.txt
```

3. Set your OpenAI API key:

```bash
export OPENAI_API_KEY="sk-..."  # mac/linux
set OPENAI_API_KEY="sk-..."  # windows
```

4. Run the app:

```bash
streamlit run app.py
```

## Notes
- This is a demo-grade implementation for learning and portfolios. For production, consider:
  - Persistent vector DB (Milvus, Pinecone, Weaviate, Chroma)
  - More robust chunking/tokenization and overlap handling
  - Caching embeddings on disk
  - Re-ranking + prompt-engineering
  - Better prompt safety handling
