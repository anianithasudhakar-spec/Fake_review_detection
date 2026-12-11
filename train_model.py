"""
train_model.py
==============
Trains a Logistic Regression classifier on a labeled fake-review dataset.

Pipeline:
  1. Load CSV (label, review, category)
  2. Clean / preprocess text (lowercase, URL/punct removal, stopword removal, lemmatization)
  3. Feature engineering:
       - TF-IDF vectors (unigrams + bigrams)
       - Linguistic cues: sentiment score, review length, repeated words,
         exclamation count, ALL-CAPS ratio, promotional-word count
  4. Train Logistic Regression
  5. Evaluate on held-out test set
  6. Persist model artefacts with joblib

Run:
    python train_model.py
"""

import os, re, string, json, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import nltk
import joblib

# ── Point NLTK to the project-local data folder ───────────────────────────────
_NLTK_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data")
if _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from scipy.sparse import hstack, csr_matrix

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ── NLTK data is pre-downloaded into ./nltk_data  (no network needed) ─────────
# If a package is missing, uncomment the lines below and run once with internet:
# for pkg in ["stopwords","wordnet","vader_lexicon","punkt","omw-1.4"]:
#     nltk.download(pkg, download_dir=_NLTK_DATA)

# ── constants ─────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join("data", "fake_reviews_sample.csv")
MODEL_DIR   = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# Words / phrases strongly associated with fake / promotional reviews
PROMO_WORDS = [
    "best ever", "must buy", "amazing", "incredible", "outstanding",
    "absolutely", "perfect", "love love", "highly recommend", "changed my life",
    "life changing", "100%", "must have", "best purchase", "unbelievable",
    "fantastic", "exceptional", "five stars", "best in the world",
    "do not miss", "rush", "hurry", "limited time", "act now",
    "buy now", "order now", "get it now", "must try", "must visit",
    "world class", "top notch", "best ever seen", "totally worth",
    "blew my mind", "jaw dropping", "game changer", "life saver",
]

# ── text cleaning ─────────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
_stop = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    """
    Lower-case, strip URLs, punctuation and stopwords, then lemmatize.
    Returns a clean string suitable for TF-IDF.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)                 # keep only letters
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in _stop and len(t) > 1]
    return " ".join(tokens)

# ── linguistic feature extraction ─────────────────────────────────────────────
sia = SentimentIntensityAnalyzer()

def linguistic_features(text: str) -> list:
    """
    Returns a list of hand-crafted numeric features that capture patterns
    common in fake reviews:
      0  - sentiment compound score (fake reviews skew very positive)
      1  - review length in words
      2  - unique-word ratio  (repetition is a fake signal)
      3  - exclamation-mark count
      4  - ALL-CAPS word ratio
      5  - promotional/exaggerated phrase count
      6  - repeated-word count (same word appears ≥ 3 times)
      7  - question mark count
      8  - average word length
    """
    raw = str(text)
    words = raw.split()
    word_count = max(len(words), 1)

    # 0 – VADER sentiment compound (-1 to +1)
    sentiment = sia.polarity_scores(raw)["compound"]

    # 1 – length
    length = word_count

    # 2 – unique ratio (low ⇒ lots of repetition)
    unique_ratio = len(set(w.lower() for w in words)) / word_count

    # 3 – exclamation count
    excl_count = raw.count("!")

    # 4 – ALL-CAPS ratio
    caps_words = [w for w in words if w.isupper() and len(w) > 1]
    caps_ratio = len(caps_words) / word_count

    # 5 – promotional-word hit count
    low = raw.lower()
    promo_count = sum(1 for pw in PROMO_WORDS if pw in low)

    # 6 – repeated-word count (word appears ≥ 3 times)
    from collections import Counter
    freq = Counter(w.lower() for w in words)
    repeat_count = sum(1 for v in freq.values() if v >= 3)

    # 7 – question marks
    q_count = raw.count("?")

    # 8 – average word length
    avg_wlen = np.mean([len(w) for w in words]) if words else 0

    return [sentiment, length, unique_ratio, excl_count,
            caps_ratio, promo_count, repeat_count, q_count, avg_wlen]

FEATURE_NAMES = [
    "sentiment", "length", "unique_ratio", "excl_count",
    "caps_ratio", "promo_count", "repeat_count", "q_count", "avg_wlen"
]

# ── load & prepare data ───────────────────────────────────────────────────────
print("Loading dataset …")
df = pd.read_csv(DATA_PATH, index_col=False)
df.columns = df.columns.str.strip().str.lower()

# Map label to binary: fake=1, genuine=0
df["label"] = df["label"].str.strip().str.lower().map({"fake": 1, "genuine": 0, "1": 1, "0": 0})
df.dropna(subset=["label", "review"], inplace=True)
df["label"] = df["label"].astype(int)

print(f"  Samples: {len(df)} | Fake: {df['label'].sum()} | Genuine: {(df['label']==0).sum()}")

# Clean text for TF-IDF
df["clean"] = df["review"].apply(clean_text)

# ── feature matrix ────────────────────────────────────────────────────────────
# Part A – TF-IDF
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),   # unigrams + bigrams
    max_features=5000,
    min_df=1,
    sublinear_tf=True,    # apply log(1+tf) dampening
)
X_tfidf = tfidf.fit_transform(df["clean"])

# Part B – Linguistic features
ling_matrix = np.array([linguistic_features(r) for r in df["review"]])
scaler = StandardScaler()
X_ling = scaler.fit_transform(ling_matrix)

# Combine: sparse TF-IDF + dense linguistic → single sparse matrix
X = hstack([X_tfidf, csr_matrix(X_ling)])
y = df["label"].values

# ── train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── model training ────────────────────────────────────────────────────────────
print("Training Logistic Regression …")
clf = LogisticRegression(
    C=1.0,
    max_iter=1000,
    class_weight="balanced",   # handles class imbalance
    solver="lbfgs",
    random_state=42,
)
clf.fit(X_train, y_train)

# ── evaluation ────────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Genuine", "Fake"]))

# Cross-validation score
cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
print(f"5-fold CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ── save artefacts ────────────────────────────────────────────────────────────
print("\nSaving model artefacts …")
joblib.dump(tfidf,  os.path.join(MODEL_DIR, "tfidf.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(clf,    os.path.join(MODEL_DIR, "classifier.pkl"))

# Save TF-IDF feature names and top weights for explainability
feature_names = list(tfidf.get_feature_names_out()) + FEATURE_NAMES
coef = clf.coef_[0]  # coefficients for class=1 (Fake)

# Top 30 TF-IDF terms most predictive of FAKE reviews
top_fake_idx  = np.argsort(coef)[-30:][::-1]
top_genuine_idx = np.argsort(coef)[:30]

top_fake_terms    = [(feature_names[i], float(coef[i])) for i in top_fake_idx]
top_genuine_terms = [(feature_names[i], float(coef[i])) for i in top_genuine_idx]

meta = {
    "accuracy": float(acc),
    "cv_mean": float(cv_scores.mean()),
    "top_fake_terms": top_fake_terms,
    "top_genuine_terms": top_genuine_terms,
    "promo_words": PROMO_WORDS,
    "feature_names": feature_names,
    "n_tfidf_features": X_tfidf.shape[1],
}
with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print("  Saved: model/tfidf.pkl, model/scaler.pkl, model/classifier.pkl, model/meta.json")
print("\nTraining complete! Run `python app.py` to start the web server.")
