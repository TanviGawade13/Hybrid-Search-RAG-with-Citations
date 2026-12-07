from setup import load_vectorstore
from ingest import ingest
from retrival import retrieval
from chunking import chunking
from generation import ask_llm

file_name = 'symptoms.pdf'

def main():
    while True:
        user_input = input("Ask anything about symptoms.pdf (Type 'q' for exit): ").strip().lower()
        if user_input == 'q':
            print('Thankyou, Goodluck! ')
            return

        if load_vectorstore()._collection.count() == 0:
            ingest(file_name)

        reranked_docs = retrieval(docs=chunking(file_name),user_input=user_input)

        response = ask_llm(reranked_docs=reranked_docs,user_query=user_input)
        print(response)

if __name__== '__main__':
    main()