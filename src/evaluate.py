import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from dataset import NewsDataset
from torch.utils.data import DataLoader

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

dataset = NewsDataset("data/test.csv", tokenizer)
loader = DataLoader(dataset, batch_size=16)

model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

model.load_state_dict(torch.load("model.pt"))
model.eval()

preds = []
labels = []

for batch in loader:
    with torch.no_grad():
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )

    logits = outputs.logits
    pred = torch.argmax(logits, dim=1)

    preds.extend(pred.numpy())
    labels.extend(batch["labels"].numpy())

acc = accuracy_score(labels, preds)
p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary")

print("Accuracy:", acc)
print("Precision:", p)
print("Recall:", r)
print("F1:", f)