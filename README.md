# Sentiment Analysis Pro

Analyzes text for sentiment, emotion, toxicity, and language
using multiple NLP models. Built with HuggingFace Transformers
and Gradio.

## What it does

- Detects positive/negative sentiment with confidence score
- Identifies 7 emotions (joy, anger, sadness, fear, etc.)
- Detects toxic content
- Identifies language of text
- Supports batch analysis of multiple texts
- Compares two texts side by side
- Saves analysis history and exports to JSON

## Setup

```bash
pip install transformers gradio matplotlib pandas torch
python app.py
```

## How to use

1. Run the app
2. Open browser at localhost:7860
3. Type text or paste multiple lines
4. Click Analyze

## Models Used

- Sentiment: distilbert-base-uncased-finetuned-sst-2
- Emotion: j-hartmann/emotion-english-distilroberta-base
- Toxicity: unitary/toxic-bert
- Language: papluca/xlm-roberta-base-language-detection

## Notes

- Works offline after first model download
- Models download automatically on first run

## Run (recommended)

Create and activate a virtual environment, install requirements, then run the app:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

To run using the workspace virtual environment detected earlier (if present):

```bash
/path/to/venv/bin/python app.py
```

## Pushing to GitHub

Initialize a repo locally, add a remote and push (example):

```bash
cd sentiment-analysis-pro
git init
git add .
git commit -m "Initial commit: Sentiment Analysis Pro"
git branch -M main
git remote add origin git@github.com:YOUR_USERNAME/sentiment-analysis-pro.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub user/org. If you prefer HTTPS remotes, use the HTTPS remote URL instead.
# sentiment-analysis
