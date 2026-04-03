"""Document ingestion pipeline: load, chunk, embed, and store."""
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, INDEX_PATH, DATA_DIR

def load_documents(data_dir=DATA_DIR):
    return DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader).load()

def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_documents(documents)

def ingest(data_dir=DATA_DIR, index_path=INDEX_PATH):
    documents = load_documents(data_dir)
    print(f"Loaded {len(documents)} documents")
    chunks = chunk_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_path)
    print(f"Index saved to {index_path}/ with {len(chunks)} chunks")
    return vectorstore
