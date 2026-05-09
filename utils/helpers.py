from datetime import datetime
import json
import os

EMOTION_EMOJI = {
    "joy": "😊",
    "anger": "😡",
    "sadness": "😢",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐",
}

history_log = []


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)


def append_history(record):
    history_log.append(record)


def format_full_report(text, sent, emotion, toxic, lang, timestamp):
    emoji = EMOTION_EMOJI.get(emotion["label"].lower(), "🤔")
    return f"""
╔══════════════════════════════════════╗
║      FULL TEXT ANALYSIS REPORT       ║
╚══════════════════════════════════════╝

📝 Text     : \"{text[:60]}...\"

📊 SENTIMENT
   Label     : {sent['label']}
   Confidence: {sent['score']:.2%}

{emoji} EMOTION
   Label     : {emotion['label'].upper()}
   Confidence: {emotion['score']:.2%}

⚠️  TOXICITY
   Label     : {toxic['label']}
   Confidence: {toxic['score']:.2%}

🌍 LANGUAGE
   Detected  : {lang['label'].upper()}

🕒 Timestamp: {timestamp}
    """


def format_comparison_report(results):
    output = "TEXT COMPARISON\n" + "=" * 40 + "\n\n"
    output += f"{'Metric':<20} {'Text 1':<20} {'Text 2'}\n"
    output += "-" * 60 + "\n"
    output += (
        f"{'Sentiment':<20} {results[0]['sentiment']:<20} "
        f"{results[1]['sentiment']}\n"
    )
    output += (
        f"{'Sent Score':<20} {results[0]['sent_score']:.2%}{'':>12} "
        f"{results[1]['sent_score']:.2%}\n"
    )
    output += (
        f"{'Emotion':<20} {results[0]['emotion']:<20} "
        f"{results[1]['emotion']}\n"
    )
    output += (
        f"{'Emo Score':<20} {results[0]['emo_score']:.2%}{'':>12} "
        f"{results[1]['emo_score']:.2%}\n"
    )
    return output


def show_history():
    if not history_log:
        return "No history yet"

    output = "ANALYSIS HISTORY\n" + "=" * 50 + "\n\n"
    for i, record in enumerate(history_log[-10:], 1):
        output += f"{i}. [{record['timestamp']}]\n"
        output += f"   Text     : {record['text'][:50]}\n"
        output += (
            f"   Sentiment: {record['sentiment']} "
            f"({record['sent_score']:.2%})\n"
        )
        output += f"   Emotion  : {record['emotion']}\n\n"

    return output


def export_history():
    if not history_log:
        return None, "No history"

    path = os.path.join(
        EXPORTS_DIR,
        f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )
    with open(path, "w", encoding="utf-8") as file:
        json.dump(history_log, file, indent=2)

    return path, f"Exported {len(history_log)} records"
