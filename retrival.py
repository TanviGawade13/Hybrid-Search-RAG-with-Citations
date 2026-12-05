from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

model_name = "sentence-transformers/all-MiniLM-L6-v2"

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

user_query = "What are the symptoms of Osteoarthriti"
retrived_chunks = vectorstore.similarity_search_with_score(query=user_query,k=4) #Returns pairs of (document, score)

for index,(document ,score) in enumerate(retrived_chunks):
    title = document.metadata['title']
    text = document.page_content
    page_number = document.metadata['page_number']
    distance_score = score

    print(title,score,page_number)