from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from dotenv import load_dotenv
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
import os
import tempfile
import uuid
import chromadb
from html import escape
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

load_dotenv()

MODEL_NAME = 'openai/gpt-oss-20b'
EMBED_NAME = 'gemini-embedding-001'

st.set_page_config(
    page_title='PDF-RAG // Neural Terminal',
    page_icon=':material/memory:',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.markdown(
    f"<style>{(Path(__file__).parent / 'styles.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)


def chip(label, value, state='on'):
    return (f"<span class='chip'><i class='dot {state}'></i>{escape(label)} "
            f"<b>{escape(value)}</b></span>")


def section(label):
    st.markdown(f"<div class='sec-label'>{escape(label)}</div>", unsafe_allow_html=True)


def resolve_google_key(user_key):
    """The user's own Google key wins; otherwise fall back to the app's default.

    The default comes from the GOOGLE_API_KEY environment variable (.env locally)
    or Streamlit secrets (hosted). It is only ever used server-side and is never
    rendered in the UI.
    """
    if user_key and user_key.strip():
        return user_key.strip(), 'user'

    default = os.getenv('GOOGLE_API_KEY')
    if not default:
        try:
            default = st.secrets.get('GOOGLE_API_KEY')
        except Exception:  # no secrets.toml configured
            default = None
    return (default, 'default') if default else (None, None)


def generate_embedding(uploaded_files, google_key):
    # Skip re-indexing on Streamlit reruns when files and key are unchanged.
    signature = (
        tuple((f.name, f.size) for f in uploaded_files),
        hash(google_key),
    )
    if st.session_state.get('files_sig') == signature and 'retriver' in st.session_state:
        return st.session_state.retriver
    st.session_state.docs = []

    st.session_state.embeddings = GoogleGenerativeAIEmbeddings(
        model=f'models/{EMBED_NAME}', google_api_key=google_key
    )

    for uploaded_file in uploaded_files:
        # A private temp file per upload, so concurrent users never collide.
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
        try:
            pages = PyPDFLoader(tmp.name).load()
        finally:
            os.remove(tmp.name)
        for page in pages:  # keep the real file name, not the temp path
            page.metadata['source'] = uploaded_file.name
        st.session_state.docs.extend(pages)

    st.session_state.splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=200
    )

    st.session_state.splitted = st.session_state.splitter.split_documents(
        st.session_state.docs
    )

    # In-memory Chroma with one collection per browser session: users never see
    # each other's documents, nothing depends on the host's disk, and re-indexing
    # replaces this session's collection instead of appending to it.
    client = chromadb.EphemeralClient()
    collection = f"pdf_{st.session_state.setdefault('uid', uuid.uuid4().hex)}"
    try:
        client.delete_collection(collection)
    except Exception:  # first upload in this session: nothing to delete
        pass

    st.session_state.vectors = Chroma.from_documents(
        st.session_state.splitted,
        embedding=st.session_state.embeddings,
        collection_name=collection,
        client=client,
    )
    st.session_state.store = {}  # new documents -> drop conversation about the old ones

    # MMR pulls a wider, de-duplicated set of chunks so that several PDFs (and
    # broad "what's in these files" questions) are all represented, instead of
    # the default top-4 nearest chunks, which can come from a single document.
    st.session_state.retriver = st.session_state.vectors.as_retriever(
        search_type='mmr', search_kwargs={'k': 8, 'fetch_k': 24}
    )
    st.session_state.files_sig = signature

    return st.session_state.retriver


def get_session_history(session_id):
    if 'store' not in st.session_state:
        st.session_state.store = {}

    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()

    return st.session_state.store[session_id]


def render_message(msg):
    is_user = msg.type == 'human'
    with st.chat_message(
        'user' if is_user else 'assistant',
        avatar=':material/person:' if is_user else ':material/smart_toy:',
    ):
        st.markdown(msg.content)


# ───────────────────────── Sidebar: control panel ─────────────────────────
with st.sidebar:
    st.markdown(
        "<div class='side-brand'>PDF<span>//</span>RAG</div>"
        "<div class='side-ver'>NEURAL TERMINAL · v2.0</div>",
        unsafe_allow_html=True,
    )

    section('Authentication')
    api_key = st.text_input('Groq API Key', type='password', placeholder='gsk_••••••••••••')

    section('Embeddings')
    user_google_key = st.text_input(
        'Google API Key (optional)', type='password', placeholder='AIza••••••••••••',
        help='Used to create document embeddings. Leave empty to use the '
             "app's shared default key. Get a free key at aistudio.google.com.",
    )
    google_key, key_source = resolve_google_key(user_google_key)
    if key_source == 'user':
        st.caption('🔑 Using **your** Google key.')
    elif key_source == 'default':
        st.caption('🔑 Using the **shared default** key (shared rate limit). '
                   'Add your own key above for reliable throughput.')
    else:
        st.caption('⚠️ No Google key available — enter one above.')

    section('Session')
    session_id = st.text_input('Session ID', value='default_session')

    section('Knowledge Base')
    uploaded_files = st.file_uploader(
        'Upload PDFs', type='pdf', accept_multiple_files=True
    )

    if api_key:
        if st.button('Purge session memory', use_container_width=True):
            get_session_history(session_id).clear()
            st.rerun()

# ───────────────────────── Main: HUD header ─────────────────────────
online = bool(api_key)
ready = online and bool(uploaded_files)

st.markdown(
    "<div class='hud-hero'>"
    "<div class='hud-eyebrow'>Retrieval-Augmented Generation · Document Intelligence</div>"
    "<div class='hud-title'>PDF<span>//</span>RAG NEURAL TERMINAL</div>"
    "<div class='hud-sub'>Conversational query interface over your private PDF corpus — "
    "history-aware retrieval, grounded answers only.</div>"
    "<div class='hud-chips'>"
    + chip('LLM', MODEL_NAME, 'on' if online else 'off')
    + chip('EMBED', EMBED_NAME, 'on' if google_key else 'off')
    + chip('VECTOR', 'chromadb', 'on' if ready else 'warn')
    + chip('LINK', 'READY' if ready else ('AWAITING DOCS' if online else 'OFFLINE'),
           'on' if ready else ('warn' if online else 'off'))
    + "</div></div>",
    unsafe_allow_html=True,
)

if not api_key:
    st.markdown(
        "<div class='boot'>"
        "<span class='ok'>[ OK ]</span> UI subsystem initialised<br>"
        "<span class='ok'>[ OK ]</span> Retrieval pipeline loaded<br>"
        "<span class='wait'>[WAIT]</span> Groq API key not detected<br>"
        "<span class='cmd'>&gt;</span> Enter your key in the control panel to begin"
        " <span class='cursor'></span></div>",
        unsafe_allow_html=True,
    )
    st.stop()

model = ChatGroq(model=MODEL_NAME, groq_api_key=api_key)

if not uploaded_files:
    st.markdown(
        "<div class='boot'>"
        "<span class='ok'>[ OK ]</span> Authentication accepted<br>"
        "<span class='wait'>[WAIT]</span> Knowledge base is empty<br>"
        "<span class='cmd'>&gt;</span> Upload one or more PDFs in the control panel"
        " <span class='cursor'></span></div>",
        unsafe_allow_html=True,
    )
    st.stop()

if not google_key:
    st.error('No Google API key available for embeddings. Enter one in the control panel.')
    st.stop()

with st.spinner('Indexing documents into vector store…'):
    try:
        retriever = generate_embedding(uploaded_files, google_key)
    except Exception as e:
        # Never echo a key back into the UI, even if an upstream error contains it.
        st.error(f"Indexing failed: {str(e).replace(google_key, '***')}")
        st.stop()

contextualize_syatem_prompt = """Given a chat history and the latest user question,
reformulate the question to make it standalone.
Do not answer, only rephrase."""

contextualize_prompt = ChatPromptTemplate.from_messages([
    ('system', contextualize_syatem_prompt),
    MessagesPlaceholder('chat_history'),
    ('human', '{input}')
])

history_aware_retriever = create_history_aware_retriever(
    model, retriever, contextualize_prompt
)

system_promt = """You are a helpful AI Assistant.
For Question Answering, answer from the provided context only.
The context is made of excerpts from one or more uploaded PDFs; each excerpt is
labelled with its source file. If the user asks what the documents are about or
asks for a summary, summarize the themes visible in the excerpts, covering every
source file that appears. Follow any length limit the user gives.
If the answer to a specific question is not in the context, say I don't know.

Context:
{context}
"""

qa_prompt = ChatPromptTemplate.from_messages([
    ('system', system_promt),
    MessagesPlaceholder('chat_history'),
    ('human', '{input}')
])

document_chain = create_stuff_documents_chain(
    model, qa_prompt,
    document_prompt=PromptTemplate.from_template(
        '[Source: {source}]\n{page_content}'
    ),
)

retrieval_chain = create_retrieval_chain(
    history_aware_retriever, document_chain
)

conversational_rag_chain = RunnableWithMessageHistory(
    retrieval_chain,
    get_session_history,
    input_messages_key='input',
    history_messages_key='chat_history',
    output_messages_key='answer'
)

session_history = get_session_history(session_id)

# ───────────────────────── Telemetry ─────────────────────────
tiles_slot = st.empty()


def render_tiles():
    tiles_slot.markdown(
        "<div class='tiles'>"
        f"<div class='tile'><div class='k'>Documents</div><div class='v'>{len(uploaded_files)}<small>PDF</small></div></div>"
        f"<div class='tile'><div class='k'>Pages</div><div class='v'>{len(st.session_state.docs)}<small>LOADED</small></div></div>"
        f"<div class='tile'><div class='k'>Chunks</div><div class='v'>{len(st.session_state.splitted)}<small>INDEXED</small></div></div>"
        f"<div class='tile'><div class='k'>Session</div><div class='v'>{len(session_history.messages)}<small>MSGS · {escape(session_id)[:18]}</small></div></div>"
        "</div>",
        unsafe_allow_html=True,
    )


render_tiles()

# ───────────────────────── Conversation ─────────────────────────
section('Transcript')

for msg in session_history.messages:
    render_message(msg)

user_input = st.chat_input('Query the knowledge base…')

if user_input:
    with st.chat_message('user', avatar=':material/person:'):
        st.markdown(user_input)

    with st.chat_message('assistant', avatar=':material/smart_toy:'):
        with st.spinner('Retrieving context · generating response…'):
            try:
                response = conversational_rag_chain.invoke(
                    {"input": user_input},
                    config={'configurable': {'session_id': session_id}}
                )
            except Exception as e:
                msg = str(e).replace(google_key, '***').replace(api_key, '***')
                st.error(f'Inference failed: {msg}')
                st.stop()
        st.markdown(response['answer'])
        render_tiles()

        sources = response.get('context', [])
        with st.expander(f'Sources · {len(sources)} chunks retrieved'):
            for n, doc in enumerate(sources, 1):
                page = doc.metadata.get('page', '?')
                src_name = os.path.basename(str(doc.metadata.get('source', 'document')))
                st.markdown(f'**[{n}]** `{src_name}` · page `{page}`')
                preview = doc.page_content[:400]
                st.caption(preview + ('…' if len(doc.page_content) > 400 else ''))
