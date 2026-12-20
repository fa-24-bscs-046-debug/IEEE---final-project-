# IMDb Sentiment Classifier: Fine-Tuned DistilBERT

IEEE LGU Student Branch, AI/ML Domain, Final Capstone Project
**Author:** Huzaifa | **Roll No:** fa-24-bscs-046 | BSCS, Section B, Lahore Garrison University
**Course context:** individual capstone (Fine-Tuned NLP Text Classifier)

## Problem statement
Read a movie review and classify it as **Positive** or **Negative** using a fine-tuned transformer, then expose the model through a simple web interface that shows the predicted category and a confidence score.

## Dataset
- **IMDb Large Movie Review Dataset** (Maas et al., 2011), loaded with Hugging Face `datasets` (`imdb`).
- 25,000 train / 25,000 test reviews, perfectly balanced (50% positive, 50% negative).
- Source: https://huggingface.co/datasets/imdb (original: https://ai.stanford.edu/~amaas/data/sentiment/)
- Citation: Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011.
- Preprocessing: HTML tag removal (`<br />`), whitespace normalisation, empty/duplicate removal. A subset (12,000 train / 5,000 test by default) is used for fast training on Colab; a 10% validation split is taken from train. Set `USE_FULL_DATA = True` for the full data.

## Model and fine-tuning
- `distilbert-base-uncased` (Hugging Face Transformers, PyTorch) with a sequence-classification head (2 labels).
- Hyperparameters: max length 256, batch size 16, learning rate 2e-5, 2 epochs, weight decay 0.01, warmup 10%, fp16 on GPU, seed 42. Best checkpoint chosen by validation F1.
- Trained on Google Colab (T4 GPU).

## Results (held-out test set)
Fill these in from `results/metrics.json` after running the notebook.

| Metric | Value |
|---|---|
| Accuracy | _TODO_ |
| Precision | _TODO_ |
| Recall | _TODO_ |
| F1-score | _TODO_ |

Plots: `results/confusion_matrix.png`, `results/training_curves.png`.

## Repository structure
```
├── IMDb_Sentiment_DistilBERT.ipynb   # data prep, fine-tuning, evaluation, saving, demo (Colab)
├── app.py                            # Gradio interface
├── requirements.txt
├── REPORT.md                         # short project report
├── results/                          # metrics.json, confusion matrix, training curves
├── screenshots/                      # app screenshots
└── model/                            # fine-tuned model (not in git; see below)
```

## Installation
```bash
git clone <your-repo-url>
cd <repo>
pip install -r requirements.txt
```

## How to reproduce
1. Open `IMDb_Sentiment_DistilBERT.ipynb` in Google Colab, choose **Runtime -> Change runtime type -> T4 GPU**, and **Run all**.
2. The notebook saves the model to `model/` (and `model.zip`) and metrics to `results/`.
3. Download `model.zip`, unzip it next to `app.py`, and run the app.

## Run the app
```bash
python app.py                                  # uses ./model
MODEL_PATH=<hf-username>/<repo> python app.py  # or load from the Hugging Face Hub
```
Open the printed local URL, enter a review, and read the predicted category and confidence.

## Fine-tuned model
The model folder is too large for git. Download link: _TODO (Google Drive / Hugging Face Hub)_. Otherwise reproduce it with the notebook as above.

## Screenshots
Add images to `screenshots/` and link them here:
`![Positive](screenshots/positive.png)` `![Negative](screenshots/negative.png)`

## Acknowledgements
IMDb dataset (Maas et al., 2011); DistilBERT (Sanh et al., 2019); Hugging Face Transformers/Datasets; Gradio. AI tools were used for assistance, and the implementation is understood and explained by the author.
