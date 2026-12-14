# ScholarSync AI — User Guide

## Getting Started
1. **Configure API Key**: Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (or enter it temporarily on the **Settings** page).
2. **Launch App**: Run `streamlit run app.py`.
3. **Create a Project & Upload Papers**: Go to **My Research Library**, create a Research Project if desired, upload one or more PDFs, and click **Process & Index Uploaded PDFs**.
4. **Verify Extraction (Optional)**: Expand any uploaded document and check **Inspect Extracted Page Text** to view raw page-by-page text and OCR status.

## Using Research Tools
- **AI Research Chat**: Select papers, adjust Top-K, ask natural-language questions, inspect citations and Evidence Verification badges, bookmark useful answers, or use the **Direct Semantic Search** tab.
- **Paper Summarizer**: Choose an indexed paper to inspect detected sections and generate an overall + section-wise grounded summary.
- **Paper Comparison**: Select 2 or more indexed papers to generate a 9-dimension comparison matrix and download it as CSV.
- **Research Gap Finder**: Select papers to review author-reported limitations, common methodologies, and potential research gaps within the analyzed set.
- **Saved Research**: Search and manage chat sessions, bookmarked answers, and saved passages.
- **Reports & Exports**: Build Literature Review Drafts (labeled for human review), Paper Summaries, Comparison Reports, Gap Reports, or Cited Q&A Reports and export as PDF, DOCX, or CSV.
- **RAG Evaluation**: Create a verified QA dataset (or download the JSON template), add expected documents/pages/keywords, run retrieval & answer evaluation, and view Plotly charts.
