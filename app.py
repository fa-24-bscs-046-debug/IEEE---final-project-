"""Gradio demo for the fine-tuned DistilBERT IMDb sentiment classifier.

Usage:
    python app.py                      # loads ./model
    MODEL_PATH=your-hf-user/repo python app.py   # loads from Hugging Face Hub
"""
import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = os.environ.get("MODEL_PATH", "./model")
MAX_LENGTH = 256

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device).eval()


def predict(text: str):
    if not text or not text.strip():
        return "Please enter some text.", {}
    inputs = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    scores = {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}
    best = max(scores, key=scores.get)
    return f"{best} ({scores[best]:.2%} confidence)", scores


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=5, label="Movie review", placeholder="Type or paste a movie review..."),
    outputs=[gr.Textbox(label="Predicted Category & Confidence"), gr.Label(label="Class probabilities")],
    title="IMDb Sentiment Classifier (Fine-tuned DistilBERT)",
    description="Enter a movie review and the model predicts whether it is Positive or Negative.",
    examples=[
        ["The movie was amazing and I really enjoyed it."],
        ["Boring plot, terrible acting. I want my two hours back."],
        ["It started slow, but the ending was genuinely moving."],
    ],
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
