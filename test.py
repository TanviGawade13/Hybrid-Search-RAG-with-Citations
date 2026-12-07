# test.py
from langchain_community.retrievers import BM25Retriever
from setup import load_vectorstore
from chunking import chunking
from retrieval import retrieval_hybrid, preprocess
from generation import build_context, build_message_list


PDF_FILE = 'symptoms.pdf'
TEST_QUERY = 'fever'

# Load once, shared by all tests
docs = chunking(PDF_FILE)
vectorstore = load_vectorstore()
keyword = BM25Retriever.from_documents(docs, preprocess_func=preprocess)
keyword.k = 3


def test_chunking_returns_documents():
    assert len(docs) > 0


def test_chunks_have_text_and_metadata():
    for doc in docs:
        assert doc.page_content.strip() != ''
        assert 'title' in doc.metadata
        assert 'page_number' in doc.metadata


def test_vectorstore_is_populated():
    assert vectorstore._collection.count() > 0


def test_retrieval_returns_results():
    results = retrieval_hybrid(vectorstore=vectorstore, keyword=keyword, user_input=TEST_QUERY)
    assert len(results) > 0


def test_retrieval_results_are_documents():
    results = retrieval_hybrid(vectorstore=vectorstore, keyword=keyword, user_input=TEST_QUERY)
    for doc in results:
        assert hasattr(doc, 'page_content')
        assert hasattr(doc, 'metadata')


def test_build_context_limits_to_four_blocks():
    results = retrieval_hybrid(vectorstore=vectorstore, keyword=keyword, user_input=TEST_QUERY)
    context = build_context(results)
    assert context.count('Source:') <= 4


def test_build_message_list_structure():
    results = retrieval_hybrid(vectorstore=vectorstore, keyword=keyword, user_input=TEST_QUERY)
    question = 'What are the symptoms of asthma?'
    messages = build_message_list(question, results)
    assert messages[0]['role'] == 'system'
    assert messages[1]['role'] == 'user'
    assert messages[1]['content'] == question


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items())
             if name.startswith('test_') and callable(obj)]
    passed = 0
    for test in tests:
        try:
            test()
            print(f'PASS  {test.__name__}')
            passed += 1
        except Exception as e:
            print(f'FAIL  {test.__name__}: {type(e).__name__}: {e}')
    print(f'\n{passed}/{len(tests)} tests passed')