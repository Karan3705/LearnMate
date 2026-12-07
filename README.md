# 📚 LearnMate – AI-Powered Learning Assistant

> Learn from videos and PDFs, ask questions with sources, and test yourself with adaptive quizzes.

LearnMate is an AI-based learning system that integrates content from multiple YouTube videos and PDF documents into a single interactive platform. Using Retrieval-Augmented Generation (RAG), it enables users to ask questions, receive accurate answers with source references, and generate adaptive quizzes for effective self-assessment.

---

## 🚀 Features

### 📺 Multi-Source Learning

* Add multiple YouTube video links
* Upload multiple PDF documents
* Automatically extracts and processes content

### ❓ Question Answering (RAG)

* Ask questions from uploaded content
* Get accurate, context-aware answers
* Includes source references:

  * 📍 YouTube timestamps
  * 📄 PDF page numbers

### 🧠 Adaptive Quiz Generation

* Generate quizzes based on:

  * Number of questions
  * Difficulty level
  * Topics
  * Selected sources (optional)
* Instant scoring with percentage-based evaluation

---

## ⚙️ Tech Stack

* **Frontend:** Streamlit
* **Backend:** Python
* **LLM:** Gemini (for answer generation and quiz creation)
* **Vector Database:** FAISS
* **Embeddings:** all-MiniLM-L6-v2
* **Data Processing:**

  * YouTube Transcript API
  * PyMuPDF (fitz) for PDF text extraction

---

## ▶️ How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/learnmate.git
cd learnmate
```

### 2. Create the project environment and install requirements

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Use the same virtual-environment interpreter to install dependencies and start
the app. This prevents packages installed for a different Python interpreter
from causing `ModuleNotFoundError` errors.

### 3. Run the App

```powershell
Set-Location backend\app
..\..\.venv\Scripts\python.exe -m streamlit run main.py
```

---

## 🔐 Environment Variables

Create a `.env` file in the root directory and add the following:

```env
# Gemini API Key
GOOGLE_API_KEY=your_api_key_here

# Model configuration
GEMINI_MODEL=gemini-2.5-flash

# Retrieval settings
MAX_CONTEXT_LENGTH=2000
DENSE_TOP_K=10
BM25_TOP_K=10
FINAL_TOP_K=5
RRF_K=60

# Query rewriting
ENABLE_QUERY_REWRITING=true
ENABLE_CONTEXTUAL_REWRITING=true
ENABLE_KEYWORD_EXPANSION=true
ENABLE_QUERY_DECOMPOSITION=true
MAX_SUBQUERIES=3
MAX_EXPANSION_TERMS=10
MAX_CONVERSATION_MESSAGES=6
QUERY_REWRITE_TIMEOUT_MS=8000
QUERY_REWRITE_MAX_INPUT_CHARS=6000

# App settings
ENV=development
DEBUG=True
```

Dense FAISS retrieval and BM25 keyword retrieval use the same embedded chunks.
Their ranked results are combined with Reciprocal Rank Fusion; the BM25 corpus is
persisted locally under `backend/app/vectorstore/indexes/` and synchronized during
ingestion. Existing `TOP_K` remains a compatibility fallback for dense and final
retrieval depth when the corresponding new setting is not provided.

Q&A and Quiz share a session-scoped retrieval service. Q&A searches all sources
loaded in the current session, while Quiz can filter to selected sources. The
service validates selected document IDs against the current Streamlit session;
this provides session isolation, not account-based authentication.

Query rewriting is conditional: simple self-contained questions stay unchanged;
follow-ups with history can receive one contextual rewrite, while technical or
compound queries can request bounded keyword expansions and subqueries in that
same optional Gemini call. Dense retrieval uses the original, contextual, and
decomposed queries; BM25 uses the original, separate expansion terms, and
decomposed queries. RRF normalizes each retriever's vote across its query lists.
Dense query embeddings are batched. Rewriting failures fall back to the original
query, and conversation history is not cached or logged.

### Comparing retrieval methods

The evaluation helper compares FAISS-only, BM25-only, and hybrid RRF retrieval
against manually labeled query/chunk pairs. It reports macro Recall@5, Recall@10,
MRR, and mean retrieval latency in milliseconds; the result depends on the
provided evaluation set and does not imply that one method is better.

Run it from `backend/app` after loading the same embedded collection and FAISS
index used by the app:

```python
from vectorstore.evaluation import EvaluationCase, compare_retrieval_methods
from vectorstore.retrieval_config import HybridRetrievalConfig

cases = [
    EvaluationCase(
        query="How does gradient descent update weights?",
        relevant_chunk_ids={"chunk_id_from_embedded_docs"},
    ),
]
report = compare_retrieval_methods(
    cases,
    embedded_docs,
    faiss_index,
    config=HybridRetrievalConfig(),
)
print(report)
```

`compare_query_rewriting_methods` reports FAISS-only, BM25-only, hybrid baseline,
contextual, keyword-expansion, decomposition, and full-rewrite variants using
Recall@5, Recall@10, MRR, and retrieval latency. Supply prebuilt
`QueryRewritePlan` values (or use `build_query_rewrite_plans`) and the current
session retrieval index. An `answer_evaluator` callback can additionally report
answer correctness and citation precision/recall/F1 when cases include expected
citation chunk IDs. No labeled answer benchmark is bundled, so these metrics
should be interpreted only with an annotated evaluation set.


---

## 💡 Use Cases

* Learn from multiple videos in one place
* Ask doubts and get answers with references
* Revise concepts using generated quizzes
* Combine learning from PDFs and videos

---

## 📊 Example Outputs

### ✅ Answer with Source

```
Answer: Gradient descent is an optimization algorithm used to minimize loss...
Source: YouTube (02:30)
```

### 📝 Quiz Example

```
Q1. What is overfitting?
A. ...
B. ...
C. ...
D. ...

Score: 80%
```

---

## 🚧 Future Improvements

* Flashcards and summaries using shared retrieval
* UI enhancements
* Personalized quiz generation
* Support for additional file formats

---

## 👨‍💻 Authors

* [Karan Tekchandani](https://github.com/Karan3705)
* [Ayush Singhal](https://github.com/ayush-3107)
