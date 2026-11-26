
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
import tempfile
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables import RunnableWithMessageHistory

load_dotenv()


def generate_embedding(uploaded_files):
    st.session_state.embeddings = OllamaEmbeddings(model='nomic-embed-text')

    if 'docs' not in st.session_state:
        st.session_state.docs = []

    temp_pdf = './temporary.pdf'

    for uploaded_file in uploaded_files:
        with open(temp_pdf, 'wb') as f:
            f.write(uploaded_file.getvalue())

        st.session_state.loader = PyPDFLoader(temp_pdf)
        st.session_state.docs.extend(st.session_state.loader.load())

    st.session_state.splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=200
    )

    st.session_state.splitted = st.session_state.splitter.split_documents(
        st.session_state.docs
    )

    st.session_state.vectors = Chroma.from_documents(
        st.session_state.splitted,
        embedding=st.session_state.embeddings,
        persist_directory='./chroma_db'
    )

    st.session_state.retriver = st.session_state.vectors.as_retriever()

    return st.session_state.retriver


st.title('Conversation RAG with PDF + Message History Groq')

api_key = st.text_input('Provide with the Groq API Key', type='password')

if api_key:

    model = ChatGroq(model='openai/gpt-oss-20b', groq_api_key=api_key)

    session_id = st.text_input(
        'Please Provide Your Session ID: ', value='default_session'
    )

    uploaded_files = st.file_uploader(
        'Upload your PDFs', type='pdf', accept_multiple_files=True
    )

    if uploaded_files:
        retriever = generate_embedding(uploaded_files)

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

        system_promt = '''You are a helpful AI Assistant.
        For Question Answering, answer from the provided context only.
        If unsure, say I don't know.

        Context:
        {context}
        '''

        qa_prompt = ChatPromptTemplate.from_messages([
            ('system', system_promt),
            MessagesPlaceholder('chat_history'),
            ('human', '{input}')
        ])

        document_chain = create_stuff_documents_chain(model, qa_prompt)

        retrieval_chain = create_retrieval_chain(
            history_aware_retriever, document_chain
        )

        def get_session_history(session_id):
            if 'store' not in st.session_state:
                st.session_state.store = {}

            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()

            return st.session_state.store[session_id]

        conversational_rag_chain = RunnableWithMessageHistory(
            retrieval_chain,
            get_session_history,
            input_messages_key='input',
            history_messages_key='chat_history',
            output_messages_key='answer'
        )

        user_input = st.text_input("Ask a Question about Your PDF")

        if user_input:

            session_history = get_session_history(session_id)

            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={'configurable': {'session_id': session_id}}
            )

            st.subheader('Assistant Answer:')
            st.write(response['answer'])

            with st.expander('Chat History'):
                st.write(session_history.messages)

else:
    st.warning('Please Enter Your API KEY to continue')
