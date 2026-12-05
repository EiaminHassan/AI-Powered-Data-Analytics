# AI-Powered E-Commerce Analytics

A Streamlit web app for exploring a synthetic Global E-Commerce Sales dataset (10,000 orders, 2021–2024).
Users ask questions in plain English; a language model writes pandas code, the code runs in a restricted
sandbox, and the app shows the answer as text, an automatically chosen chart and exportable PDF/Word reports.
It also offers comparative analysis and data storytelling.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Run

```bash
streamlit run app.py
```

## Test

```bash
pytest -q
```

Full documentation arrives in Phase 9.
