import os, json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import joblib

# Load seed data
rows = [json.loads(x) for x in open("data/raw/seed.jsonl")]
df = pd.DataFrame(rows)

# Features + labels
text = (df["subject"].fillna("") + " " + df["snippet"].fillna("")).astype(str)
y = df["label"]

# Vectorize
tfidf = TfidfVectorizer(ngram_range=(1,2))
X = tfidf.fit_transform(text)

# Train on ALL data (tiny bootstrap set)
clf = CalibratedClassifierCV(LinearSVC(), method="sigmoid", cv=2)
clf.fit(X, y)
print("✅ Trained on all data (no test split)")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump({"tfidf": tfidf, "clf": clf}, "models/email_priority_v1.pkl")
print("✅ Model saved to models/email_priority_v1.pkl")
