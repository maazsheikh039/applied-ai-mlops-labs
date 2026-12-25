import time
import pandas as pd
from transformers import pipeline

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
clf = pipeline("sentiment-analysis", model=MODEL_ID, device=-1)

samples = [
    "Thank you, the replacement FitBand 5 works perfectly.",
    "This is very frustrating! My order ORD-583920 still has not arrived.",
    "The package for order ORD-120934 was delivered to the wrong address.",
    "I am not unhappy with how quickly you fixed my invoice.",
    "Great, the app crashed again. Just what I needed.",
    "How do I change the email address on my account?",
]
for s, r in zip(samples, clf(samples, truncation=True)):
    print(f"{r['label']:8s} {r['score']:.3f} {s}")

df = pd.read_csv("data/tickets.csv").drop_duplicates("text").sample(300, random_state=42)
t0 = time.time()
res = clf(df["text"].tolist(), truncation=True, batch_size=16)
dt = time.time() - t0
df["sentiment"] = [r["label"] for r in res]

print(f"\nScored {len(df)} tickets in {dt:.1f}s ({len(df)/dt:.1f} tickets/s on CPU)")
print("Share NEGATIVE per category:")
print(df.groupby("category")["sentiment"].apply(lambda s: (s == "NEGATIVE").mean()).round(2).to_string())

clf.model.save_pretrained("models/sentiment")
clf.tokenizer.save_pretrained("models/sentiment")
print("\nSaved model + tokenizer to models/sentiment")
