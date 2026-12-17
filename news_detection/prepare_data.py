import pandas as pd

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real])
data["text"] = data["title"] + " " + data["text"]
data = data[["text", "label"]].sample(frac=1, random_state=42)

data.to_csv("big_dataset.csv", index=False)
print("Done! Total rows:", len(data))