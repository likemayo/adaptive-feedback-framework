# Adaptive Feedback Framework

Three-layer error classification + Bayesian Knowledge Tracing for programming education.

## Project Overview

Classifies student Python errors across three taxonomy layers:
- **Surface Error** — IEEE 1044-2009 (syntax / runtime / logical / semantic / type / resource)
- **Cognitive Cause** — Zehetmeier et al. 2015 (misconception / slip / lack_of_knowledge / overload / transfer_error)
- **Bloom's Level** — Anderson & Krathwohl 2001 (remember / understand / apply / analyze / evaluate / create)

## Key Files

| File | Purpose |
|---|---|
| `classifier.py` | Error-message-only classifier (rule-based + Gemini fallback) |
| `code_classifier.py` | Full code-aware classifier (AST + LLM) |
| `ast_analyzer.py` | Static code analysis — extracts signals from student code |
| `llm_backends.py` | Pluggable LLM backends: Ollama / Groq / Gemini |
| `bkt.py` | Bayesian Knowledge Tracing implementation + EM fitting |
| `data_loader.py` | KDD Cup 2010 loader with synthetic fallback |
| `refactory_loader.py` | Runs Refactory dataset through the full pipeline |
| `evaluate.py` | End-to-end evaluation (classifier accuracy + BKT RMSE) |
| `visualize.py` | Generates paper figures (Figs 1–5) |

## Dataset Paths

| Dataset | Path | Notes |
|---|---|---|
| Refactory (real student code) | `data/refactory/extracted/data/` | 1,946 buggy Python submissions, 5 questions |
| KDD Cup 2010 | `data/algebra_2005_2006_train.txt` | Download from CMU DataShop if needed |
| Synthetic (fallback) | Generated at runtime | Used automatically if KDD Cup file not present |

## How to Run

```bash
# Install dependencies
pip3 install google-generativeai matplotlib numpy groq

# Set API key (Groq free tier)
export GROQ_API_KEY=your_key   # or put in .env

# Run classifier demo (no API key needed)
python3 classifier.py

# Run full evaluation pipeline
python3 evaluate.py

# Run on real student data (Refactory)
python3 refactory_loader.py --max 20

# Generate all paper figures
python3 visualize.py

# Full code-aware classification (needs LLM key)
python3 code_classifier.py
```

## Environment

- Python 3.10+
- API key: `GROQ_API_KEY` in `.env` (gitignored)
- LLM priority: Ollama (local) → Groq → Gemini
- All outputs saved to `outputs/`
