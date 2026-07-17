from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb

def create_vectorDB(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )

    chunks = splitter.split_documents(docs)

    embedding = HuggingFaceEmbeddings(model_name = "BAAI/bge-small-en-v1.5")
    client = chromadb.PersistentClient(path="StudyHelper")
    
    Chroma.from_documents(
        documents= chunks,
        embedding= embedding,
        client= client,
        collection_name="study_helper",
        persist_directory= "StudyHelper"
    )

    print("Vector DB Created")

