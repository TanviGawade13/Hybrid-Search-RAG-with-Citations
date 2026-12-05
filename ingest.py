from langchain_huggingface import HuggingFaceEmbeddings
from chunking import chunking
import hashlib
import os 
from dotenv import load_dotenv
from langchain_chroma import Chroma

load_dotenv()
model_name = "sentence-transformers/all-MiniLM-L6-v2"
file_name = 'symptoms.pdf'

embedding_model = HuggingFaceEmbeddings(
    model_name=model_name,
    encode_kwargs={'normalize_embeddings':True}
) #we create this model object to pass it in the vector store

vectorstore = Chroma(
    collection_name='symptoms_data',
    embedding_function=embedding_model,
    persist_directory='./chroma_db',
    collection_metadata={'hnsw:space':'cosine'}
) #we create the db here and then add the documents later 

docs = chunking(file_name) #docs has a list of Document objects that are already chunked and converted into documents

def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs] #we loop over each doc and create a id for each doc using pagecontent and then store all the ids as a list 

ids = generate_id(docs) #this contains a list of ids 
vectorstore.add_documents(docs , ids=ids)  #docs is a list of documents and ids is a list of ids


print(vectorstore._collection.count())