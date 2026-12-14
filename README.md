# ScholarSync AI
### Autonomous Research Paper Assistant Using Retrieval-Augmented Generation (RAG)

ScholarSync AI is an end-to-end, RAG-powered academic research platform designed for B.Tech AI & Data Science demonstration and extensible SaaS deployment. Researchers can upload multiple PDFs (including scanned documents via Tesseract OCR), search semantically across documents, ask grounded questions with page-verified citations, summarize papers section-by-section, compare methodologies across papers, uncover potential research gaps within a collection, evaluate RAG performance, and export structured reports.

---

## Problem Statement
- Manually reading lengthy academic papers is time-consuming.
- Keyword search misses semantic paraphrases and conceptual links.
- General-purpose AI chatbots often hallucinate unsupported claims or fake citations.
- Comparing methodologies, datasets, metrics, and limitations across multiple papers is tedious.
- Identifying underexplored directions across a literature set requires structured cross-paper synthesis.

## Objectives
1. Ground all question-answering, summarization, comparison, and gap analysis in uploaded research PDFs using RAG.
2. Preserve exact document and page-number provenance from PDF extraction through vector retrieval and citation verification.
3. Detect scanned PDF pages and apply Tesseract OCR automatically.
4. Provide an evidence verification layer and quantitative RAG evaluation dashboard without fabricated metrics.

---

## Key Features
- **Multi-User Authentication & Isolated Workspaces**: SQLite user accounts with PBKDF2-HMAC-SHA256 salted password hashing, Sign In / Create Account tabs, one-click **Continue as Demo Guest**, sidebar profile badge & Logout, and strict per-user isolation (`data/user_<id>/` storage, SQLite DB, and `scholarsync_user_<id>` ChromaDB collections).
- **Landing Dashboard**: Workspace KPIs, quick cross-workspace search, recent documents, and activity timeline.
- **Multi-PDF Library & Project Management**: Batch upload, SHA-256 duplicate detection, PDF validation, project organization, reprocessing, and synchronized SQLite + ChromaDB deletion.
- **PyMuPDF + Tesseract OCR Pipeline**: Page-preserving extraction with automatic OCR fallback for image-only/scanned pages and an extracted-text verification viewer.
- **Chunking, Embeddings & Persistent Vector DB**: 1000-char / 200-overlap recursive chunking, Sentence Transformers (`all-MiniLM-L6-v2`), and persistent ChromaDB cosine search.
- **Hybrid Retrieval (BM25 + Vector Search)**: Combines `rank-bm25` lexical keyword matching with dense ChromaDB semantic retrieval via Reciprocal Rank Fusion (RRF) so exact technical terms, formulas, and datasets are retrieved alongside semantic paraphrases.
- **Universal Metadata & Math Normalization**: Structured first-page metadata extraction (Title, Authors, Year) and NFKC Unicode + regex math deduplication with clean LaTeX rendering (`$...$` / `$$...$$`).
- **Hybrid Local-First Open-Source LLM & LoRA Fine-Tuning**: Runs open-source `Qwen/Qwen2.5-0.5B-Instruct` / `Qwen/Qwen2.5-1.5B-Instruct` locally with custom PEFT LoRA/QLoRA adapters (`models/scholarsync-lora-adapter/`), automatic `local_files_only` offline support, and **Cloud Lightweight Fallback Mode** (Hugging Face Inference API via `HF_TOKEN`) for 1 GB RAM Streamlit Community Cloud deployments.
- **Grounded AI Research Chat & Strict Context Verification**: Multi-document conversational QA with strict non-hallucination prompting, follow-up history, Top-K filtering, and resilient retry/fallback handling.
- **Page-Wise Citations & Evidence Verification**: Verifies cited passages against extracted page text, audits inline `[Document, p. X]` references, flags unsupported claims, and detects contradictory evidence across documents.
- **Section-Wise Paper Summarizer**: Detects and merges academic sections (with sequential page-range fallback and smart handling of non-empirical conceptual papers) plus one-click saving to Saved Research.
- **Cross-Paper Comparison**: Compares 2+ papers across 9 structured dimensions in a word-wrapped comparison matrix, marking unavailable fields as `Not reported`.
- **Research Gap Finder**: Surfaces author-reported limitations, recurring methods/datasets, collection-scoped potential gaps, future directions, and suggested research questions.
- **RAG & Model Evaluation Dashboard**: Computes Precision@K, Recall@K, retrieval latency, faithfulness, citation accuracy, and answer relevance alongside LoRA training/validation loss curves (`training/outputs/loss_curve.png`).
- **Saved Research & Reports/Exports**: Persistent chat sessions, bookmarked answers, saved passages, and clean PDF / DOCX / CSV report exports (with Literature Review Drafts clearly labeled for human review).

---

## Technology Stack
- **Frontend**: Python, Streamlit, Custom CSS (`Emerald & Slate Academic` Dark and Light themes), Plotly
- **Backend, Local LLM & Fine-Tuning**: Python, PyTorch, Hugging Face `transformers`, `peft`, `trl`, `accelerate`, `datasets`, `huggingface-hub`, LangChain (`langchain`, `langchain-core`, `langchain-text-splitters`) via modular Hybrid `LLMService`
- **PDF & OCR**: PyMuPDF (`fitz`), Tesseract OCR (`pytesseract`), Pillow
- **Embeddings, Vector Store & Hybrid Search**: Sentence Transformers (`all-MiniLM-L6-v2`), ChromaDB (persistent cosine HNSW), `rank-bm25`
- **Database & Export**: SQLite3, Pandas, ReportLab (PDF), `python-docx` (DOCX)
- **Testing**: `pytest`

---

## Project Directory Structure
```text
scholare_AI/
├── app.py
├── auth.py
├── config.py
├── packages.txt
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── pages/
│   ├── __init__.py
│   ├── dashboard.py
│   ├── library.py
│   ├── research_chat.py
│   ├── summarizer.py
│   ├── comparison.py
│   ├── research_gap.py
│   ├── saved_research.py
│   ├── reports.py
│   ├── evaluation.py
│   └── settings.py
├── core/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── ocr_processor.py
│   ├── text_chunker.py
│   ├── embedding_manager.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── rag_pipeline.py
│   ├── citation_manager.py
│   ├── answer_verifier.py
│   ├── summarizer.py
│   ├── comparison_engine.py
│   ├── research_gap_engine.py
│   └── evaluation_engine.py
├── database/
│   ├── __init__.py
│   ├── db_manager.py
│   └── models.py
├── services/
│   ├── __init__.py
│   ├── llm_service.py
│   ├── document_service.py
│   ├── chat_service.py
│   ├── report_service.py
│   └── export_service.py
├── components/
│   ├── __init__.py
│   ├── auth_ui.py
│   ├── sidebar.py
│   ├── cards.py
│   ├── citations.py
│   ├── charts.py
│   └── styles.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_pdf_processor.py
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   ├── test_citations.py
│   ├── test_rag.py
│   ├── test_evaluation.py
│   ├── test_upgrades.py
│   ├── test_summarizer_improvements.py
│   ├── test_generalized_pipeline.py
│   ├── test_math_pipeline.py
│   ├── test_auth_isolation.py
│   ├── test_local_llm.py
│   ├── test_training_pipeline.py
│   └── test_ui_smoke.py
├── training/
│   ├── __init__.py
│   ├── train.py
│   ├── data/
│   │   └── research_qa.jsonl
│   └── outputs/
│       ├── loss_curve.png
│       └── training_metrics.json
├── models/
│   └── scholarsync-lora-adapter/
├── docs/
│   ├── architecture.md
│   ├── workflow.md
│   └── user_guide.md
└── data/
    ├── uploads/
    ├── processed/
    ├── chroma_db/
    ├── exports/
    └── evaluations/
```

---

## Installation & Setup

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install Python dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **(Optional for scanned PDFs) Install Tesseract OCR**
   - Windows: Install Tesseract OCR and ensure `tesseract.exe` is on `PATH` or set `TESSERACT_CMD` in `.env`.
   - Digital PDFs work cleanly without Tesseract.

4. **Configure Environment Variables (Optional for Local Mode)**
   ```powershell
   copy .env.example .env
   ```
   - **Local Fine-Tuned Mode (Offline Capable)**: Works out of the box with `LLM_MODE=auto` using the local Qwen base model + PEFT LoRA adapter (`models/scholarsync-lora-adapter/`).
   - **Cloud Lightweight Fallback Mode (Streamlit Community Cloud)**: Set `HF_TOKEN` in `.env` (locally) or `st.secrets` (on Streamlit Cloud) to route inference to Hugging Face Inference API without exceeding 1 GB cloud RAM.

5. **Fine-Tune the LoRA / QLoRA Adapter Locally**
   ```powershell
   python -m training.train --model Qwen/Qwen2.5-0.5B-Instruct --epochs 1
   ```
   Automatically uses 4-bit QLoRA when a CUDA GPU + `bitsandbytes` are available and falls back cleanly to CPU-compatible LoRA otherwise, saving the adapter to `models/scholarsync-lora-adapter/` and plotting `training/outputs/loss_curve.png`.

---

## Running the Application
```powershell
streamlit run app.py
```

## Running Automated Tests
```powershell
pytest -v
```

---

## Evaluation Metrics
- **Precision@K**: Fraction of top-K retrieved chunks matching expected source document/page/keywords.
- **Recall@K**: Fraction of expected document/page targets retrieved within top-K.
- **Retrieval Response Time (ms)**: Query embedding + ChromaDB cosine search latency.
- **Answer Faithfulness**: Human-reviewed score (`0.0–1.0`) when supplied, or fraction of answer claims verified against retrieved passages.
- **Citation Accuracy**: Ratio of valid citations present in retrieved context to all inline citations referenced in the answer.
- **Answer Relevance**: Token F1 overlap against the manually verified reference answer.

## Documentation
- [System Architecture](docs/architecture.md)
- [Module Workflows](docs/workflow.md)
- [User Guide](docs/user_guide.md)

## Known Limitations & Future Scope
- **Limitations**:
  - Tesseract OCR requires the external `tesseract` binary on the host machine to process image-only scanned PDFs.
  - Automated claim verification (`AnswerVerifier`) uses heuristic lexical/numeric alignment rather than formal NLI entailment.
  - Research gap analysis is strictly scoped to the uploaded document collection and does not search external live citation indexes.
- **Future Scope**:
  - Add OpenAI and Groq adapters in `services/llm_service.py`.
  - Add dense cross-encoder reranking on top of hybrid BM25 + vector retrieval.
  - Add cloud object storage and OAuth/SSO integration for enterprise SaaS deployment.
