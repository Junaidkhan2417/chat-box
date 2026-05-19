import streamlit as st
from dotenv import load_dotenv
import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_openai import ChatOpenAI
from langchain_classic.chains.question_answering import load_qa_chain

load_dotenv()

# Streamlit UI
st.title("📄 AI PDF Chatbot using RAG")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:

    # Save uploaded PDF
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    docs = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

    # Store in vector DB
    vectorstore = FAISS.from_documents(docs, embeddings)

    st.success("PDF processed successfully!")

    # User question
    query = st.text_input("Ask a question from the PDF")

    if query:

        # Similarity search
        matched_docs = vectorstore.similarity_search(query)

        # Load LLM
        llm = ChatOpenAI(
            temperature=0,
            model="gpt-3.5-turbo"
        )

        # QA chain
        chain = load_qa_chain(llm, chain_type="stuff")

        # Generate answer
        response = chain.run(
            input_documents=matched_docs,
            question=query
        )

        st.write("### Answer")
        st.write(response)