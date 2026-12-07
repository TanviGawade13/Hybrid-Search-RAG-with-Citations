from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={'normalize_embeddings':True}
    )

def load_vectorstore():
    return Chroma(
        collection_name='symptoms_data',
        embedding_function=load_embedding_model(),
        persist_directory="./chroma",
        collection_metadata={'hnsw:space':'cosine'}
    )