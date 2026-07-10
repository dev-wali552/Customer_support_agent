from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import Chroma
import os
import shutil

def build_vectorstore():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    FILE_PATH = os.path.join(BASE_DIR, "company_data.txt")
    PERSIST_DIR = os.path.join(BASE_DIR, "vectorstore")

    # Always start clean — never trust leftover state from a previous run
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)

    loader = TextLoader(FILE_PATH, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    split = splitter.split_documents(docs)

    embeddings = CohereEmbeddings(
        cohere_api_key=os.getenv("COHERE_API_KEY"),
        model="embed-english-v3.0"
    )
    vectorstore = Chroma.from_documents(
        documents=split,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    return vectorstore