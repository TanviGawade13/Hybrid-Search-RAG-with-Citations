from sentence_transformers import SentenceTransformer
from chunking import chunking
import os 
from dotenv import load_dotenv
import chromadb

load_dotenv()
model_name = "sentence-transformers/all-MiniLM-L6-v2"
file_name = 'symptoms.pdf'

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name='symptoms_data',
    metadata ={'hnsw:space':"cosine"} #Distance setting and this uses cosine distance not cosine similarity
)

model = SentenceTransformer(model_name)

chunks = chunking(file_name)

for index,chunk in enumerate(chunks):
    text = chunk['text']
    embedding = model.encode(text).tolist()
    title = chunk['title']
    pagenumber = ", ".join(map(str, chunk['page_number']))
    id = title + "-" + str(index)

    collection.add(
        ids=[id],
        embeddings= [embedding],
        documents= [text],
        metadatas=[{
            'title':title,
            "page_number":pagenumber
        }]
    )

    print(id, len(embedding),title, pagenumber)


