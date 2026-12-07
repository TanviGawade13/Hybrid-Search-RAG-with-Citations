from chunking import chunking
import hashlib
from setup import load_vectorstore

def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs] #we loop over each doc and create a id for each doc using pagecontent and then store all the ids as a list 

def ingest(file_name):
    docs = chunking(file_name)
    ids = generate_id(docs)
    load_vectorstore().add_documents(docs , ids=ids)