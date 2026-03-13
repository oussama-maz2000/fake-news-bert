# Fake News Detection with BERT

This project trains a transformer-based classifier to detect fake news articles.
We fine-tune **bert-base-uncased** on a labeled dataset of real and fake news headlines.

## Features

- Transformer model (BERT)
- PyTorch + HuggingFace
- Reproducible training
- Error analysis notebook

## Dataset

Fake and Real News Dataset (Kaggle)

The dataset is split into:

- Train: 70%
- Validation: 15%
- Test: 15%

## Training

Run training with:

```bash
bash run.sh
```

or

```bash
python src/train.py \
--model bert-base-uncased \
--batch_size 16 \
--lr 2e-5 \
--epochs 3
```

## Evaluation

```bash
python src/evaluate.py
```

Metrics reported:

- Accuracy
- Precision
- Recall
- F1 score

## Reproducibility

Seeds are fixed for:

- Python
- NumPy
- PyTorch

## Example Results

| Metric    | Value |
| --------- | ----- |
| Accuracy  | 0.94  |
| F1 Score  | 0.93  |
| Precision | 0.92  |
| Recall    | 0.94  |
