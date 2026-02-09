import os
import glob
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import TokenTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from dotenv import load_dotenv

load_dotenv()

# Configuration
DATA_DIR = "./data"
COLLECTION_NAME = "ai_agent"
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

def ingest_docs():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created {DATA_DIR}. Please put your files there.")
        return

    # Load Documents
    print("Loading documents...")
    docs = []
    
    # Text Files
    txt_files = glob.glob(os.path.join(DATA_DIR, "**/*.txt"), recursive=True)
    for f in txt_files:
        try:
            loader = TextLoader(f, encoding='utf-8')
            docs.extend(loader.load())
        except Exception as e:
            print(f"Error loading {f}: {e}")

    # PDF Files
    pdf_files = glob.glob(os.path.join(DATA_DIR, "**/*.pdf"), recursive=True)
    for f in pdf_files:
        try:
            loader = PyPDFLoader(f)
            docs.extend(loader.load())
        except Exception as e:
            print(f"Error loading {f}: {e}")

    if not docs:
        print("No documents found in ./data (checked .txt and .pdf)")
        return

    print(f"Loaded {len(docs)} documents.")

    # Split Documents
    # n8n uses TokenSplitter with size 300, overlap 30
    text_splitter = TokenTextSplitter(chunk_size=300, chunk_overlap=30)
    splits = text_splitter.split_documents(docs)
    print(f"Split into {len(splits)} chunks.")

    # Embeddings
    if not GOOGLE_API_KEY:
        print("Error: GOOGLE_API_KEY not found in environment variables.")
        return

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=GOOGLE_API_KEY)

    # Qdrant Client
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    # Check/Create Collection
    try:
        if not client.collection_exists(COLLECTION_NAME):
            print(f"Creating collection {COLLECTION_NAME}...")
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        return

    # Store
    print("Indexing documents...")
    try:
        QdrantVectorStore.from_documents(
            splits,
            embeddings,
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            collection_name=COLLECTION_NAME,
            force_recreate=True
        )
        print("Ingestion complete!")
    except Exception as e:
        print(f"Error indexing documents: {e}")

if __name__ == "__main__":
    ingest_docs()
