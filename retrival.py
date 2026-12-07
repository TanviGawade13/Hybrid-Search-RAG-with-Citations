import re
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from chunking import chunking 

model_name = "sentence-transformers/all-MiniLM-L6-v2"
file_name = 'symptoms.pdf'
docs = chunking(file_name)

embedding_model = HuggingFaceEmbeddings(
    model_name=model_name,
    encode_kwargs={'normalize_embeddings':True}
)

vectorstore = Chroma(
    collection_name='symptoms_data',
    embedding_function=embedding_model,
    persist_directory='./chroma_db',
    collection_metadata={'hnsw:space':'cosine'}
)

semantic = vectorstore.as_retriever(search_kwargs={'k': 3})

def preprocess(text):
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())

keyword = BM25Retriever.from_documents(docs, preprocess_func=preprocess)
keyword.k = 3

ensemble = EnsembleRetriever(retrievers=[semantic, keyword],weights=[0.4,0.6])

user_input = "my lips and fingers look bluish when I'm unwell"

retrived_ensemble = ensemble.invoke(user_input)
retrived_sementic = semantic.invoke(user_input)
retrived_keyword = keyword.invoke(user_input)
