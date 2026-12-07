from pypdf import PdfReader
from langchain_core.documents import Document

def chunking(file_name):
    reader = PdfReader(file_name)
    chunks = []
    content = ''
    heading = ''
    pages = []

    for i in range(len(reader.pages)):
        page = reader.pages[i]
        text = page.extract_text() or  ""
        lines_list = text.splitlines() #this has a list of lines
        for line in lines_list:
            text = line.strip()
            if text !='' and len(text)<50 and not text.endswith('.'):
                if heading != '':
                    chunks.append({
                        'title':heading,
                        'page_number':pages,
                        'text':content.strip()
                    })
                heading = text
                content = ''
                pages = []
            else:
                content += " " + text
                if i not in pages:
                    pages.append(i)


    chunks.append({
        'title':heading,
        'page_number':pages,
        'text':content.strip()
    })  #for the last chunk

    final_chunks = []
    for chunk in chunks:
        if chunk['text'].strip() != '':
            final_chunks.append(chunk)

    documents = []

    for chunk in final_chunks:
        doc = Document(
            page_content=chunk['text'],
            metadata={'title':chunk['title'],'page_number': ", ".join(map(str, chunk['page_number']))}
        )
        documents.append(doc)

    return documents
