from fastapi import FastAPI
from pydantic import BaseModel
import joblib

MODEL = joblib.load("models/email_priority_v1.pkl")
tfidf, clf = MODEL["tfidf"], MODEL["clf"]

app = FastAPI()

class EmailIn(BaseModel):
    subject: str = ""
    snippet: str = ""

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/predict")
def predict(e: EmailIn):
    txt = (e.subject or "") + " " + (e.snippet or "")
    X = tfidf.transform([txt])
    probs = clf.predict_proba(X)[0]
    label = clf.classes_[probs.argmax()]
    return {"label": label, "probs": dict(zip(clf.classes_, map(float, probs)))}
