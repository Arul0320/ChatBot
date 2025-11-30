import streamlit as st
import os
from extract_text import extract_text_from_pdf
from chunker import naive_sentence_chunker
from embedder import Embedder
from vectorstore_faiss import FaissVectorStore
from retriever import Retriever
from generator_llm import answer_with_openai
import tempfile

st.set_page_config(page_title='RAG Document Chatbot', layout='wide')
st.title('📚 RAG Document Chatbot')

st.sidebar.header('Upload & Index')
uploaded_files = st.sidebar.file_uploader('Upload PDF(s)', accept_multiple_files=True, type=['pdf'])
chunk_size_words = st.sidebar.number_input('Max words per chunk (approx)', min_value=50, max_value=1000, value=200)
reindex = st.sidebar.button('Index uploaded files')

if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
    st.session_state.embedder = None
    st.session_state.documents = []

def index_files(files):
    all_chunks = []
    metadatas = []
    for f in files:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(f.read())
            tmp.flush()
            text = extract_text_from_pdf(tmp.name)
        chunks = naive_sentence_chunker(text, max_tokens=chunk_size_words)
        for c in chunks:
            metadatas.append({
                'text': c['text'],
                'source': getattr(f, 'name', 'uploaded'),
                'chunk_id': c['chunk_id']
            })
            all_chunks.append(c['text'])
    if not all_chunks:
        return None
    embedder = Embedder()
    embeddings = embedder.embed(all_chunks)
    dim = embeddings.shape[1]
    vs = FaissVectorStore(dim=dim)
    vs.add(embeddings, metadatas)
    st.session_state.vectorstore = vs
    st.session_state.embedder = embedder
    st.session_state.documents = metadatas
    return vs

if reindex:
    if not uploaded_files:
        st.sidebar.warning('Please upload at least one PDF before indexing.')
    else:
        with st.spinner('Indexing files...'):
            vs = index_files(uploaded_files)
        if vs:
            st.sidebar.success('Indexing complete!')

col1, col2 = st.columns([2, 3])
with col1:
    st.header('Ask a question')
    question = st.text_area('Enter your question here', height=120)
    top_k = st.slider('Top-k retrieved chunks', min_value=1, max_value=10, value=4)
    if st.button('Get Answer'):
        if not st.session_state.vectorstore or not st.session_state.embedder:
            st.error('No index found. Please upload PDFs and click `Index uploaded files` in the sidebar.')
        elif not question.strip():
            st.info('Type a question first.')
        else:
            retriever = Retriever(st.session_state.embedder, st.session_state.vectorstore)
            context = retriever.get_context(question, top_k=top_k)
            with st.spinner('Generating answer from LLM...'):
                answer = answer_with_openai(context, question)
            st.success('Answer')
            st.write(answer)
            st.markdown('---')
            st.subheader('Retrieved Context (top results)')
            st.write(context)

with col2:
    st.header('Indexed Documents')
    if st.session_state.documents:
        for d in st.session_state.documents[:50]:
            st.markdown(f"**Source:** {d.get('source')}  \n\n**Chunk id:** {d.get('chunk_id')}\n\n{d.get('text')[:400]}...\n")
    else:
        st.info('No documents indexed yet. Upload PDFs and click `Index uploaded files`.')

st.sidebar.markdown('---')
st.sidebar.markdown('Made with ❤️ — RAG Document Chatbot')
