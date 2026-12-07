# Document Q&A

A command-line question-answering tool that retrieves information from `symptoms.pdf` and generates concise answers with citations to the source title and page. It combines semantic search with keyword search, then sends the top retrieved passages to a Groq-hosted language model.

> **Scope:** This project answers from the bundled source document only. It is not a diagnostic or treatment tool. Check the cited pages in the PDF and consult a qualified clinician for medical decisions.

## How it works

1. `chunking.py` extracts PDF text and groups it into chunks based on short, heading-like lines. Each chunk keeps its title and page number metadata.
2. `ingest.py` embeds the chunks and stores them in a persistent Chroma collection under `./chroma`.
3. `retrieval.py` combines Chroma semantic search (`k=3`) and BM25 keyword search (`k=3`) with weights of `0.4` and `0.6`.
4. `generation.py` passes up to four retrieved passages to Groq and asks the model to answer only from those passages with citations.
5. `main.py` runs an interactive command-line loop.

## Requirements

- Python (a modern Python 3 version compatible with the pinned packages)
- A Groq API key
- Internet access on first run to download the sentence-transformer embedding model and to call Groq

## Setup

Open a terminal in the project directory and create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root and add your Groq API key:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Keep `.env` private; do not commit or share your API key.

## Run

Make sure `symptoms.pdf` is in the project root, then run:

```powershell
python main.py
```

Enter a question at the prompt. Type `q` to exit. On the first run, the application ingests the PDF into `./chroma`; later runs reuse that vector store. If you replace or edit the source PDF, remove the existing `chroma` directory before running again so the document is re-ingested.

## Tests

Run the included lightweight checks with:

```powershell
python test.py
```

The checks cover PDF chunking, chunk metadata, vector store contents, hybrid retrieval, context size, and message construction. They load the project PDF and vector store; generation tests require a configured Groq key because `generation.py` checks for it when imported.

## Project files

| File               | Purpose                                                               |
| ------------------ | --------------------------------------------------------------------- |
| `main.py`          | Interactive command-line application and ingestion-on-first-run logic |
| `chunking.py`      | Extracts and groups PDF text into LangChain documents                 |
| `ingest.py`        | Adds document chunks and IDs to Chroma                                |
| `setup.py`         | Configures the embedding model and persistent vector store            |
| `retrieval.py`     | Combines semantic and BM25 keyword retrieval                          |
| `generation.py`    | Builds the source-grounded prompt and calls Groq                      |
| `test.py`          | Lightweight checks for the pipeline                                   |
| `symptoms.pdf`     | Source document queried by the application                            |
| `requirements.txt` | Pinned Python dependencies                                            |
| `.env`             | Local Groq API key configuration (create this yourself)               |
| `chroma/`          | Persistent local vector-store data created by ingestion               |

## Notes

- The model is configured as `openai/gpt-oss-20b` through Groq's OpenAI-compatible API.
- The embedding model is `sentence-transformers/all-MiniLM-L6-v2`.
- The BM25 index is built in memory from the PDF chunks each time the app starts; Chroma persists on disk.
- PDF chunk boundaries are inferred from short lines that do not end with a period, so results depend on the source PDF's formatting.
