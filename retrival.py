import re
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from setup import load_vectorstore
from chunking import chunking 

def preprocess(text):
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())

def retrieval(docs,user_input):
    semantic = load_vectorstore().as_retriever(search_kwargs={'k': 3})
    keyword = BM25Retriever.from_documents(docs, preprocess_func=preprocess)
    keyword.k = 3
    ensemble = EnsembleRetriever(retrievers=[semantic, keyword],weights=[0.4,0.6])
    reranked_docs = ensemble.invoke(user_input) 

    return reranked_docs