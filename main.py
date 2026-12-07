from setup import load_vectorstore
from chunking import chunking
from ingest import ingest
from retrieval import retrieval_hybrid
from retrieval import preprocess
from generation import ask_llm
from langchain_community.retrievers import BM25Retriever

file_name = 'symptoms.pdf'

def main():
    vectorstore = load_vectorstore()
    if vectorstore._collection.count() == 0:
        print("performed ingestion")
        ingest(file_name)
    docs = chunking(file_name)
    keyword = BM25Retriever.from_documents(docs, preprocess_func=preprocess)
    keyword.k = 3

    while True:
        user_input = input("Ask anything about symptoms.pdf (Type 'q' for exit): ").strip().lower()
        if user_input == 'q':
            print('Thankyou, Goodluck! ')
            return

        reranked_docs = retrieval_hybrid(vectorstore,keyword,user_input)
        response = ask_llm(user_input,reranked_docs)
        print(response)

if __name__== '__main__':
    main()