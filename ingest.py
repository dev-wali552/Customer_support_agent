from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import Chroma
import os
import shutil

def build_vectorstore(force_rebuild: bool = False):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    FILE_PATH = os.path.join(BASE_DIR, "company_data.txt")
    PERSIST_DIR = os.path.join(BASE_DIR, "vectorstore")

    embeddings = CohereEmbeddings(
        cohere_api_key=os.getenv("COHERE_API_KEY"),
        model="embed-english-v3.0"
    )

    # if a rebuild is forced (e.g. you edited company_data.txt), wipe the old one first
    if force_rebuild and os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)

    # if the folder already exists and has files in it, it's already embedded — just load it
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    # otherwise, this is a first-time build
    loader = TextLoader(FILE_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        documents=split,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    return vectorstore