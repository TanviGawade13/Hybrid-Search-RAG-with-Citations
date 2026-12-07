import re
from langchain_classic.retrievers import EnsembleRetriever
from chunking import chunking 

def preprocess(text):
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())

def retrieval_hybrid(vectorstore,keyword,user_input):
    semantic = vectorstore.as_retriever(search_kwargs={'k': 3})
    ensemble = EnsembleRetriever(retrievers=[semantic, keyword],weights=[0.4,0.6])
    reranked_docs = ensemble.invoke(user_input) 

    return reranked_docs