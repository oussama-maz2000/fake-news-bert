import torch
import argparse
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW
from dataset import NewsDataset

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="bert-base-uncased")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--epochs", type=int, default=3)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)

train_dataset = NewsDataset("data/train.csv", tokenizer)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

model = AutoModelForSequenceClassification.from_pretrained(
    args.model,
    num_labels=2
)

optimizer = AdamW(model.parameters(), lr=args.lr)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

for epoch in range(args.epochs):
    model.train()
    total_loss = 0

    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=mask, labels=labels)

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    print(f"Epoch {epoch+1} loss:", total_loss / len(train_loader))

torch.save(model.state_dict(), "model.pt")