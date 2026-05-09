import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def _figure_to_image(fig, facecolor="#1a1a2e"):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=facecolor)
    buf.seek(0)
    image = Image.open(buf)
    plt.close(fig)
    return image


def generate_gauge_chart(sent_score, emo_score, tox_score):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.patch.set_facecolor("#1a1a2e")

    items = [
        ("Sentiment", sent_score, "#00ff88"),
        ("Emotion", emo_score, "#ff6b6b"),
        ("Confidence", tox_score, "#ffd93d"),
    ]

    for ax, (title, score, color) in zip(axes, items):
        ax.set_facecolor("#16213e")
        sizes = [score, 1 - score]
        colors = [color, "#2d2d2d"]
        ax.pie(sizes, colors=colors, startangle=90, wedgeprops=dict(width=0.4))
        ax.set_title(title, color="white", fontsize=12, pad=10)
        ax.text(
            0,
            0,
            f"{score:.0%}",
            ha="center",
            va="center",
            color="white",
            fontsize=16,
            fontweight="bold",
        )

    fig.tight_layout()
    return _figure_to_image(fig)


def generate_batch_chart(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("#1a1a2e")

    sent_counts = df["Sentiment"].value_counts()
    colors = ["#00ff88" if value == "POSITIVE" else "#ff6b6b" for value in sent_counts.index]

    axes[0].set_facecolor("#16213e")
    axes[0].bar(sent_counts.index, sent_counts.values, color=colors)
    axes[0].set_title("Sentiment Distribution", color="white")
    axes[0].tick_params(colors="white")

    emo_counts = df["Emotion"].value_counts()
    axes[1].set_facecolor("#16213e")
    axes[1].pie(emo_counts.values, labels=emo_counts.index, autopct="%1.1f%%")
    axes[1].set_title("Emotion Distribution", color="white")

    fig.tight_layout()
    return _figure_to_image(fig)


def generate_compare_chart(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    categories = ["Sentiment\\nScore", "Emotion\\nScore"]
    x = range(len(categories))
    width = 0.3

    ax.bar(
        [i - width / 2 for i in x],
        [results[0]["sent_score"], results[0]["emo_score"]],
        width,
        label="Text 1",
        color="#00ff88",
        alpha=0.8,
    )
    ax.bar(
        [i + width / 2 for i in x],
        [results[1]["sent_score"], results[1]["emo_score"]],
        width,
        label="Text 2",
        color="#ff6b6b",
        alpha=0.8,
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(categories, color="white")
    ax.tick_params(colors="white")
    ax.set_title("Text Comparison", color="white", fontsize=14)
    ax.legend(facecolor="#2d2d2d", labelcolor="white")
    ax.set_ylim(0, 1)
    ax.spines[:].set_color("#444")

    fig.tight_layout()
    return _figure_to_image(fig)
