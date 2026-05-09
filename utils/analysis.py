from datetime import datetime

import pandas as pd
from transformers import pipeline

from utils.charts import generate_batch_chart, generate_compare_chart, generate_gauge_chart
from utils.helpers import append_history, format_comparison_report, format_full_report

print("Loading models...")
sentiment_model = pipeline("sentiment-analysis")
emotion_model = pipeline(
    "text-classification", model="j-hartmann/emotion-english-distilroberta-base"
)
toxic_model = pipeline("text-classification", model="unitary/toxic-bert")
language_model = pipeline(
    "text-classification", model="papluca/xlm-roberta-base-language-detection"
)
print("All models loaded!")


def full_analysis(text):
    if not text.strip():
        return "Enter some text", None

    sent = sentiment_model(text)[0]
    emotion = emotion_model(text)[0]
    toxic = toxic_model(text)[0]
    lang = language_model(text)[0]

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    result = {
        "text": text,
        "sentiment": sent["label"],
        "sent_score": sent["score"],
        "emotion": emotion["label"],
        "emo_score": emotion["score"],
        "toxic": toxic["label"],
        "tox_score": toxic["score"],
        "language": lang["label"],
        "timestamp": timestamp,
    }
    append_history(result)

    output = format_full_report(text, sent, emotion, toxic, lang, timestamp)
    chart = generate_gauge_chart(sent["score"], emotion["score"], toxic["score"])
    return output, chart


def batch_analyze(texts):
    if not texts.strip():
        return "Enter texts", None

    lines = [line for line in texts.strip().split("\n") if line.strip()]
    results = []

    for line in lines:
        sent = sentiment_model(line)[0]
        emotion = emotion_model(line)[0]
        results.append(
            {
                "Text": line[:40] + "..." if len(line) > 40 else line,
                "Sentiment": sent["label"],
                "Score": f"{sent['score']:.2%}",
                "Emotion": emotion["label"],
            }
        )

    df = pd.DataFrame(results)
    chart = generate_batch_chart(df)
    return df.to_string(index=False), chart


def compare_texts(text1, text2):
    if not text1.strip() or not text2.strip():
        return "Enter both texts", None

    results = []
    for label, text in (("Text 1", text1), ("Text 2", text2)):
        sent = sentiment_model(text)[0]
        emotion = emotion_model(text)[0]
        results.append(
            {
                "label": label,
                "sentiment": sent["label"],
                "sent_score": sent["score"],
                "emotion": emotion["label"],
                "emo_score": emotion["score"],
            }
        )

    output = format_comparison_report(results)
    chart = generate_compare_chart(results)
    return output, chart
