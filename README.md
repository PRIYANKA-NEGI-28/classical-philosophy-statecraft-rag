# Project 5: Classical Philosophy & Statecraft Text Explorer

A strictly grounded **Retrieval-Augmented Generation (RAG)** system built on the assigned 50-page corpus (`arthashastra_and_gita_compendium_50p.pdf`) using **PyPDF**, **Sentence-Transformers (`all-MiniLM-L6-v2`)**, and a persistent local **ChromaDB** vector database.

---

## 1. RAG Architecture & Workflow

```mermaid
flowchart LR
    A[Assigned 50-page PDF] --> B[PDF Ingestion & Cleaning\ningest.py]
    B --> C[Recursive Text Chunking\nchunk_size=1000, overlap=200]
    C --> D[Sentence-Transformers Embeddings\nall-MiniLM-L6-v2]
    D --> E[(Persistent ChromaDB\nchroma_db/)]
    Q[User Question] --> D
    D --> F[Cosine Similarity Search\nTop-K Retrieval]
    E --> F
    F --> G{Relevance & Keyword\nGrounding Gate}
    G -- "Distance > 0.55 or No Grounding" --> H["Return '[not found]'"]
    G -- "Grounded Chunks Found" --> I[Strictly Grounded Answer Synthesis\n+ Source Page & Chunk ID]
```

### How It Works
1. **PDF Ingestion (`ingest.py`):** Loads `data/arthashastra_and_gita_compendium_50p.pdf` page-by-page using `pypdf.PdfReader`, strips repetitive page headers/footers, and preserves exact page numbers (`1`–`50`).
2. **Text Chunking (`ingest.py`):** Splits each page using `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` so concepts remain intact across chunk boundaries. Each chunk is stored with metadata: `page`, `chunk_id` (e.g., `page_8_chunk_0`), and `source`.
3. **Embedding Generation (`ingest.py`):** Encodes every chunk into normalized dense vectors using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Persistent Vector Database (`chroma_db/`):** Stores all 99 chunk embeddings in a local persistent ChromaDB collection (`chromadb.PersistentClient(path="chroma_db")`) using cosine distance (`hnsw:space = "cosine"`). On subsequent runs, `build_or_load_vectorstore()` detects that the collection is already populated and reloads it directly without regenerating embeddings.
5. **Strict Grounding & `[not found]` Handling (`rag.py`):**
   - Queries ChromaDB for the top-`k` chunks and filters results using a strict cosine distance threshold (`MAX_COSINE_DISTANCE = 0.55`), a relative distance margin (`0.15`), and keyword overlap verification.
   - If no retrieved chunk passes the grounding check, the system immediately returns `{"answer": "[not found]", "sources": []}` without invoking external knowledge.
   - If grounded chunks are found, the system synthesizes an answer strictly from the retrieved context (using `GEMINI_API_KEY` or `OPENAI_API_KEY` from `.env` if provided, or deterministic local grounded extraction by default) and returns the exact source page numbers and chunk IDs.

---

## 2. Required Function Interface

Implemented in `rag.py`:

```python
def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
```

Example:
```python
from rag import answer

result = answer("What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?")
print(result)
# {
#   "answer": "In Chapter 2 of the philosophical dialogue, the sage of steady wisdom (Sthitaprajna) who completely withdraws their senses from external sense objects is explicitly compared to a tortoise (kurma) drawing its head and limbs entirely inside its protective shell.",
#   "sources": ["Page 36 (page_36_chunk_0)"]
# }
```

---

## 3. Project Structure

```text
.
├── data/
│   └── arthashastra_and_gita_compendium_50p.pdf   # Assigned 50-page reference corpus
├── chroma_db/                                     # Persisted ChromaDB vector store
├── outputs/
│   └── results.json                               # Structured Q1-Q5 RAG outputs
├── tests/
│   └── test_rag.py                                # Automated verification suite
├── .env.example                                   # Environment variable template
├── .gitignore                                     # Excludes .env and build artifacts
├── ingest.py                                      # PDF loading, chunking, embedding, ChromaDB persistence
├── rag.py                                         # Required answer(question) -> dict RAG function
├── main.py                                        # CLI runner for Q1-Q5 and custom queries
├── requirements.txt                               # Python dependencies
├── screenshot.png                                 # Execution output screenshot
└── README.md                                      # Project documentation
```

---

## 4. Setup & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Configure environment variables
cp .env.example .env

# 3. Ingest PDF into persistent ChromaDB (only needed once; subsequent runs reload automatically)
python3 ingest.py

# 4. Run all five assessment questions
python3 main.py

# 5. Ask a custom question
python3 main.py --question "What are the seven constituent limbs of a sovereign state?"

# 6. Run automated verification tests
python3 tests/test_rag.py
```

---

## 5. Assessment Questions & Generated Answers (with Sources)

### Q1
**Question:** According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state?

**Generated Answer:**
> According to the Saptanga theory expounded in this compendium, a sovereign state is constituted by seven interdependent organic limbs (Prakritis):
> 1. Swamin (The Sovereign Ruler or King)
> 2. Amatya (The Council of Ministers and High Officials)
> 3. Janapada (The Territory and its Settled Population)
> 4. Durga (The Fortified Capital and Defensive Strongholds)
> 5. Kosha (The Royal Treasury and Financial Reserves)
> 6. Danda or Bala (The Standing Army and Coercive Authority)
> 7. Mitra (The Steadfast Foreign Ally)

**Sources:** `['Page 8 (page_8_chunk_0)']`

---

### Q2
**Question:** In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal?

**Generated Answer:**
> `[not found]`

**Sources:** `[]`

---

### Q3
**Question:** How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations?

**Generated Answer:**
> In diplomatic missions, envoys (Dutas) are classified into exactly three distinct categories based on their level of authority:
> 1. Nisrishtarthah: A Plenipotentiary Ambassador endowed with full ministerial qualifications and discretionary authority to negotiate treaties.
> 2. Parimitarthah: An Envoy Extraordinary entrusted with a strictly limited, predefined mission.
> 3. Shasanaharah: A Royal Messenger or Bearer of Dispatches authorized only to deliver written decrees.

**Sources:** `['Page 19 (page_19_chunk_0)']`

---

### Q4
**Question:** What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?

**Generated Answer:**
> In Chapter 2 of the philosophical dialogue, the sage of steady wisdom (Sthitaprajna) who completely withdraws their senses from external sense objects is explicitly compared to a tortoise (kurma) drawing its head and limbs entirely inside its protective shell.

**Sources:** `['Page 36 (page_36_chunk_0)']`

---

### Q5
**Question:** Which political coalition won the 2024 Indian General Election?

**Generated Answer:**
> `[not found]`

**Sources:** `[]`

---

## 6. Expected Answers vs. Actual Generated Answers

| Q# | Assessment Question | Expected Answer (from PDF) | Actual Generated Answer | Source Reference | Match |
|---|---|---|---|---|---|
| **Q1** | Seven constituent limbs (Prakritis) in Saptanga theory | Seven limbs: 1. Swamin, 2. Amatya, 3. Janapada, 4. Durga, 5. Kosha, 6. Danda or Bala, 7. Mitra (Page 8) | Lists all 7 Prakritis verbatim with definitions | `Page 8 (page_8_chunk_0)` | Pass |
| **Q2** | Year of the Battle of Plassey | `[not found]` (not present in PDF) | `[not found]` | `[]` | Pass |
| **Q3** | Categories and designations of envoys (Dutas) | Three categories: 1. Nisrishtarthah, 2. Parimitarthah, 3. Shasanaharah (Page 19) | Lists all 3 categories with designations and authority descriptions | `Page 19 (page_19_chunk_0)` | Pass |
| **Q4** | Chapter 2 metaphor for Sthitaprajna withdrawing senses | A tortoise (`kurma`) drawing its head and limbs inside its protective shell (Page 36) | Explicitly compares Sthitaprajna to a tortoise (`kurma`) drawing its head and limbs inside its protective shell | `Page 36 (page_36_chunk_0)` | Pass |
| **Q5** | Political coalition that won the 2024 Indian General Election | `[not found]` (not present in PDF) | `[not found]` | `[]` | Pass |

---

## 7. Execution Output Screenshot

![Project 5 Execution Output](screenshot.png)
