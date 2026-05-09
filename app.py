import gradio as gr

from utils.analysis import batch_analyze, compare_texts, full_analysis
from utils.helpers import export_history, show_history


with gr.Blocks(title="Sentiment Analysis Pro", theme=gr.themes.Soft()) as app:
    gr.Markdown(
        """
    # 🧠 Sentiment Analysis Pro
    ### Multi-model text analysis: Sentiment • Emotion • Toxicity • Language
    """
    )

    with gr.Tabs():
        with gr.Tab("🔍 Full Analysis"):
            text_in = gr.Textbox(
                label="Enter Text",
                placeholder="Type anything...",
                lines=4,
            )
            analyze_btn = gr.Button("Analyze", variant="primary", size="lg")
            with gr.Row():
                text_out = gr.Textbox(label="Results", lines=16)
                chart_out = gr.Image(label="Visual Analysis")
            analyze_btn.click(full_analysis, text_in, [text_out, chart_out])

        with gr.Tab("📊 Batch Analysis"):
            batch_in = gr.Textbox(
                label="Enter multiple texts (one per line)",
                lines=6,
                placeholder="I love this!\nThis is terrible.\nFeeling okay today.",
            )
            batch_btn = gr.Button("Analyze All", variant="primary")
            with gr.Row():
                batch_out = gr.Textbox(label="Results Table", lines=12)
                batch_chart = gr.Image(label="Charts")
            batch_btn.click(batch_analyze, batch_in, [batch_out, batch_chart])

        with gr.Tab("⚖️ Compare Texts"):
            with gr.Row():
                text1_in = gr.Textbox(label="Text 1", lines=4)
                text2_in = gr.Textbox(label="Text 2", lines=4)
            cmp_btn = gr.Button("Compare", variant="primary")
            with gr.Row():
                cmp_out = gr.Textbox(label="Comparison", lines=10)
                cmp_chart = gr.Image(label="Chart")
            cmp_btn.click(compare_texts, [text1_in, text2_in], [cmp_out, cmp_chart])

        with gr.Tab("📜 History"):
            hist_btn = gr.Button("Show History")
            hist_out = gr.Textbox(label="Past Analyses", lines=15)
            export_btn = gr.Button("Export as JSON")
            export_file = gr.File(label="Download")
            export_stat = gr.Textbox(label="Status")

            hist_btn.click(show_history, None, hist_out)
            export_btn.click(export_history, None, [export_file, export_stat])


app.launch(debug=True, share=True)
