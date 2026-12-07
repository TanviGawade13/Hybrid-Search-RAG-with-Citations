# test.py
# Hit-rate test for the semantic, BM25, and ensemble retrievers.
# Setup mirrors retrieval.py.

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from chunking import chunking

K = 3

# (question, [acceptable expected titles])
TEST_CASES = [
    # Exact rare terms
    ("cyanosis", ["Chronic Obstructive Pulmonary Disease"]),
    ("crepitus", ["Osteoarthritis"]),
    ("Kayser-Fleischer rings", ["Wilson's Disease"]),
    ("koilonychia", ["Iron Deficiency Anemia"]),

    # Symptom-only
    ("pill-rolling tremor", ["Parkinson's Disease"]),
    ("rice-water stools and leg cramps after watery diarrhea", ["Cholera"]),
    ("morning stiffness lasting over an hour", [
        "Rheumatoid Arthritis",
        "Polymyalgia Rheumatica",
        "Ankylosing Spondylitis",
    ]),

    # Paraphrase
    ("a red, scaly, silvery patch on my elbows and scalp that itches", ["Psoriasis"]),

    # Ambiguous: any correct respiratory or cardiac disease counts
    ("shortness of breath", [
        "Asthma",
        "Chronic Obstructive Pulmonary Disease",
        "Heart Failure",
        "Hypertension",
        "Pulmonary Embolism",
        "Pneumonia",
    ]),
]


def normalize(text):
    return str(text).strip().lower()


def build_retrievers():
    docs = chunking('symptoms.pdf')

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={'normalize_embeddings': True},
    )

    vectorstore = Chroma(
        collection_name='symptoms_data',
        embedding_function=embedding_model,
        persist_directory='./chroma_db',
        collection_metadata={'hnsw:space': 'cosine'},
    )

    semantic = vectorstore.as_retriever(search_kwargs={'k': K})
    import re

    def preprocess(text):
        return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())

    keyword = BM25Retriever.from_documents(docs, preprocess_func=preprocess)
    keyword.k = K

    ensemble = EnsembleRetriever(retrievers=[semantic, keyword])

    return {
        "semantic": lambda q, k: semantic.invoke(q)[:k],
        "bm25": lambda q, k: keyword.invoke(q)[:k],
        "ensemble": lambda q, k: ensemble.invoke(q)[:k],
    }


def evaluate(name, retrieve, k=K):
    hits = 0
    rows = []

    for question, expected_titles in TEST_CASES:
        docs = retrieve(question, k)
        returned = [normalize(d.metadata.get("title", "")) for d in docs]
        accepted = {normalize(t) for t in expected_titles}
        hit = any(title in accepted for title in returned)
        hits += int(hit)
        rows.append((question, expected_titles, hit, returned))

    total = len(TEST_CASES)
    print(f"\n=== {name} (k={k}) ===")
    for question, expected_titles, hit, returned in rows:
        status = "HIT " if hit else "MISS"
        print(f"[{status}] {question!r}")
        print(f"        expected one of: {expected_titles}")
        print(f"        got: {returned}")
    print(f"Hit rate: {hits}/{total} = {hits / total:.0%}")

    misses = [q for q, _, hit, _ in rows if not hit]
    if misses:
        print("Misses:")
        for q in misses:
            print(f"  - {q!r}")

    return hits / total


def main():
    retrievers = build_retrievers()
    summary = {name: evaluate(name, fn, K) for name, fn in retrievers.items()}

    print("\n=== Summary ===")
    for name, rate in summary.items():
        print(f"{name:10s} {rate:.0%}")


if __name__ == "__main__":
    main()