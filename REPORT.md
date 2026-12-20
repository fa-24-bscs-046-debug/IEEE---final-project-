# Short Project Report: Fine-Tuned NLP Text Classifier

**Huzaifa | fa-24-bscs-046 | BSCS Section B | Lahore Garrison University**
IEEE LGU Student Branch, AI/ML Final Capstone

## 1. Problem
Automatically classify movie reviews as positive or negative (binary text classification / sentiment analysis). Useful for summarising audience opinion at scale.

## 2. Dataset
IMDb Large Movie Review Dataset (Maas et al., 2011): 25k train and 25k test reviews, balanced. I removed HTML tags, normalised whitespace and dropped empty or duplicate reviews. For speed I used a stratified subset (12,000 train, 5,000 test) and held out 10% of the training data as validation, so the test set was never used for model selection.

## 3. Model
DistilBERT (`distilbert-base-uncased`) is a distilled version of BERT: about 40% smaller and 60% faster while keeping about 97% of BERT's language-understanding performance. It was pretrained on large text corpora, so it already knows general language patterns. I added a classification head and fine-tuned the whole network on the IMDb reviews. Text is converted to sub-word tokens by the matching WordPiece tokenizer (max length 256, dynamic padding).

## 4. Fine-tuning process
Hugging Face `Trainer` on a Colab T4 GPU: 2 epochs, batch size 16, learning rate 2e-5 with 10% warmup and linear decay, weight decay 0.01, mixed precision (fp16), seed 42. The checkpoint with the best validation F1 was kept. Fine-tuning (rather than training from scratch) works because the pretrained weights transfer language knowledge, so a small learning rate and few epochs are enough.

## 5. Results
Test set metrics (from `results/metrics.json`):

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| _TODO_ | _TODO_ | _TODO_ | _TODO_ |

Discussion: _TODO. Comment on the confusion matrix (which class is confused more), the training curves (any overfitting after epoch 1 or 2), and 2-3 misclassified examples (sarcasm, mixed reviews, truncation of long reviews)._

## 6. Application
A Gradio interface (`app.py`) accepts a review, runs the fine-tuned model, and shows the predicted category plus the softmax confidence for each class. Screenshots are in `screenshots/`.

## 7. Limitations and future work
Reviews longer than 256 tokens are truncated; sarcasm and mixed sentiment are hard; the model is trained on movie reviews and may not transfer to other domains. Future work: full dataset, longer sequences, multi-class sentiment, domain adaptation.

## References
Sanh et al. (2019) DistilBERT; Maas et al. (2011) IMDb dataset; Hugging Face Transformers documentation.
