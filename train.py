from pathlib import Path
import json
import re
import string
import joblib
import nltk
import pandas as pd

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "train.txt"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

def get_stopwords():
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))

STOP_WORDS = get_stopwords()

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join(ch for ch in text if not ch.isdigit())
    text = "".join(ch for ch in text if ch.isascii())
    tokens = re.findall(r"\b\w+\b", text)
    tokens = [word for word in tokens if word not in STOP_WORDS]
    return " ".join(tokens)

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Put the original semicolon-separated train.txt file in the data/ folder."
        )

    df = pd.read_csv(DATA_PATH, sep=";", header=None, names=["text", "emotion"], encoding="utf-8")
    df = df.dropna(subset=["text", "emotion"]).copy()
    df["text"] = df["text"].astype(str).map(clean_text)
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
    df = df[df["text"].str.len() > 0]

    if df["emotion"].nunique() < 2:
        raise ValueError("At least two emotion classes are required to train the classifier.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["emotion"], test_size=0.30, random_state=42
    )

    pipeline = Pipeline([
        ("vectorizer", CountVectorizer(ngram_range=(1, 2))),
        ("tfidf", TfidfTransformer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "emotion_pipeline.joblib")

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_count": int(df["emotion"].nunique()),
        "classes": sorted(df["emotion"].unique().tolist()),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=sorted(df["emotion"].unique())).tolist()
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Training complete. Test accuracy: {accuracy:.4%}")
    print(f"Model saved to: {MODEL_DIR / 'emotion_pipeline.joblib'}")
    print(f"Metrics saved to: {REPORT_DIR / 'metrics.json'}")

if __name__ == "__main__":
    main()
