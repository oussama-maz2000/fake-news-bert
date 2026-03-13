import pandas as pd
from sklearn.model_selection import train_test_split

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 1
real["label"] = 0

data = pd.concat([fake, real])
data = data[["text", "label"]]

train, temp = train_test_split(data, test_size=0.3, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)

train.to_csv("data/train.csv", index=False)
val.to_csv("data/val.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("Dataset prepared!")