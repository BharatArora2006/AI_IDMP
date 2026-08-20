
# Investment Data Platform — AI MVP

## Demo date
Sunday, 23 August 2026.

## Four client-requested AI capabilities
1. AI-assisted automated column mapping
2. Extraction from unstructured PDF statements
3. Natural-language Text-to-SQL
4. Data Quality Assistant

## Run locally

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Optional AI:
```bash
set OPENAI_API_KEY=your_key
set OPENAI_MODEL=gpt-4.1-mini
```

The application also has deterministic demo fallbacks so the UI can be demonstrated without an API key.

## Important demo positioning
This is a proof-of-concept, not a production financial data platform. AI suggestions must be reviewed/approved before production ingestion. Deterministic validation should remain the control layer for critical data-quality checks.
