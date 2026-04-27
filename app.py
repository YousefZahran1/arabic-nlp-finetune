"""Hugging Face Spaces Gradio entry point.

After the LoRA fine-tune completes (v0.2 milestone), set the env var
`HF_MODEL_ID` to the published model name and Spaces will serve it.

Until then, this app falls back to the zero-shot baseline so reviewers see
something working when they hit the Space URL.

Deploy:
  1. huggingface-cli login
  2. Create Space at https://huggingface.co/new-space (SDK=Gradio)
  3. huggingface-cli upload --repo-type=space YousefZahran1/arabic-saudi-sentiment . .
"""
from __future__ import annotations

import os

import gradio as gr

LABELS_AR = ["إيجابي", "محايد", "سلبي"]
LABELS_EN = ["positive", "neutral", "negative"]


def _build_classifier():
    """Prefer the fine-tuned model if HF_MODEL_ID is set; else use zero-shot."""
    from transformers import pipeline  # type: ignore

    finetuned = os.environ.get("HF_MODEL_ID")
    if finetuned:
        clf = pipeline("text-classification", model=finetuned, device=-1)

        def classify(text: str) -> dict:
            out = clf(text, top_k=None)
            return {item["label"]: float(item["score"]) for item in out}

        return classify, "fine-tuned"

    # Zero-shot fallback
    clf = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        device=-1,
    )

    def classify(text: str) -> dict:
        out = clf(text, candidate_labels=LABELS_AR, multi_label=False)
        return {label: float(score) for label, score in zip(out["labels"], out["scores"])}

    return classify, "zero-shot baseline"


classifier, mode = _build_classifier()

description_md = f"""
# Arabic / Saudi-dialect Sentiment

**Mode:** `{mode}`

Type a sentence in Arabic. Model returns probability across positive / neutral / negative.

> When the LoRA fine-tune is published, set the Space secret `HF_MODEL_ID` to switch from baseline to fine-tuned.
"""


def predict(text: str) -> dict:
    if not text or not text.strip():
        return {"محايد": 1.0}
    return classifier(text)


with gr.Blocks(title="Arabic Sentiment") as demo:
    gr.Markdown(description_md)
    with gr.Row():
        with gr.Column(scale=2):
            inp = gr.Textbox(
                label="نص عربي / Arabic text",
                placeholder="مثال: حقق المنتخب فوزاً تاريخياً اليوم.",
                lines=3,
                rtl=True,
            )
            btn = gr.Button("Classify", variant="primary")
        with gr.Column(scale=1):
            out = gr.Label(num_top_classes=3, label="Sentiment probabilities")

    btn.click(fn=predict, inputs=inp, outputs=out)
    gr.Examples(
        examples=[
            "حقق المنتخب السعودي فوزاً تاريخياً اليوم في كأس العالم",
            "تأخر الرواتب يثير غضب الموظفين في القطاع الحكومي",
            "افتتاح خط مترو جديد في العاصمة هذا الأسبوع",
        ],
        inputs=inp,
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
