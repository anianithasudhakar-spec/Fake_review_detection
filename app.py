"""
app.py
======
Flask backend for the Fake Review Detector.

Endpoints:
  GET  /                  → Home page
  GET  /analyze           → Single-review analysis page
  GET  /bulk              → Bulk upload page
  GET  /history           → History / dashboard page
  POST /api/predict       → Single review prediction (JSON)
  POST /api/bulk          → CSV/TXT bulk prediction (file upload)
  GET  /api/history       → Retrieve past analyses (JSON)
  GET  /api/stats         → Aggregate statistics (JSON)
"""

import os, re, string, json, datetime, io, csv, traceback, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import sqlite3
import nltk

# ── Point NLTK to the project-local data folder (no network needed) ───────────
_BASE = os.path.dirname(os.path.abspath(__file__))
_NLTK_DATA = os.path.join(_BASE, "nltk_data")
if _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)

from flask import (Flask, request, jsonify, render_template,
                   g, send_from_directory)
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import StandardScaler

from nltk.corpus import stopwords as nltk_stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter

# ── app setup ─────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "model")
DB_PATH    = os.path.join(BASE_DIR, "reviews.db")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# ── load model artefacts ──────────────────────────────────────────────────────
def load_model():
    """Load TF-IDF vectorizer, scaler, classifier and metadata from disk."""
    try:
        tfidf      = joblib.load(os.path.join(MODEL_DIR, "tfidf.pkl"))
        scaler     = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        classifier = joblib.load(os.path.join(MODEL_DIR, "classifier.pkl"))
        with open(os.path.join(MODEL_DIR, "meta.json")) as f:
            meta = json.load(f)
        return tfidf, scaler, classifier, meta
    except FileNotFoundError:
        return None, None, None, None

tfidf, scaler, classifier, meta = load_model()
MODEL_READY = tfidf is not None

# ── helpers (shared with train_model.py) ──────────────────────────────────────
lemmatizer = WordNetLemmatizer()
_stop = set(nltk_stopwords.words("english"))
sia   = SentimentIntensityAnalyzer()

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

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in _stop and len(t) > 1]
    return " ".join(tokens)

def linguistic_features(text: str) -> list:
    raw   = str(text)
    words = raw.split()
    word_count = max(len(words), 1)

    sentiment   = sia.polarity_scores(raw)["compound"]
    length      = word_count
    unique_ratio = len(set(w.lower() for w in words)) / word_count
    excl_count  = raw.count("!")
    caps_words  = [w for w in words if w.isupper() and len(w) > 1]
    caps_ratio  = len(caps_words) / word_count
    low         = raw.lower()
    promo_count = sum(1 for pw in PROMO_WORDS if pw in low)
    freq        = Counter(w.lower() for w in words)
    repeat_count = sum(1 for v in freq.values() if v >= 3)
    q_count     = raw.count("?")
    avg_wlen    = float(np.mean([len(w) for w in words])) if words else 0.0

    return [sentiment, length, unique_ratio, excl_count,
            caps_ratio, promo_count, repeat_count, q_count, avg_wlen]

# ── explanation helpers ───────────────────────────────────────────────────────
def find_suspicious_words(text: str, top_n: int = 10) -> list:
    """
    Returns words/phrases from the review that are top-weighted fake indicators
    in the trained model (by TF-IDF coefficient).
    """
    if not MODEL_READY:
        return []
    top_fake_set = {term for term, _ in meta.get("top_fake_terms", [])[:40]}
    low = text.lower()
    words = re.findall(r"\b\w+\b", low)
    # unigrams
    found = set()
    for w in words:
        clean_w = lemmatizer.lemmatize(w)
        if clean_w in top_fake_set or w in top_fake_set:
            found.add(w)
    # bigrams
    for i in range(len(words) - 1):
        bg = f"{words[i]} {words[i+1]}"
        if bg in top_fake_set:
            found.add(bg)
    # promotional phrases
    for pw in PROMO_WORDS:
        if pw in low:
            found.add(pw)
    return list(found)[:top_n]

def build_reasons(text: str, fake_prob: float, features: list) -> list:
    """
    Generate human-readable explanation bullets for why a review was flagged.
    Combines model-based signals with rule-based linguistic cues.
    """
    reasons = []
    (sentiment, length, unique_ratio, excl_count,
     caps_ratio, promo_count, repeat_count, q_count, avg_wlen) = features

    # Rule-based signals
    if promo_count >= 2:
        reasons.append(f"Contains {promo_count} exaggerated or promotional phrase(s) "
                       f"(e.g. 'best ever', 'must buy', 'amazing')")
    if excl_count >= 3:
        reasons.append(f"Unusually high exclamation mark count ({excl_count}), "
                       "a common pattern in fake reviews")
    if caps_ratio > 0.15:
        pct = int(caps_ratio * 100)
        reasons.append(f"{pct}% of words are ALL-CAPS — typical of promotional/fake content")
    if repeat_count >= 2:
        reasons.append(f"{repeat_count} word(s) repeated 3+ times — sign of artificial inflation")
    if unique_ratio < 0.65 and length > 10:
        reasons.append("Low vocabulary diversity — many words repeated, suggesting templated text")
    if sentiment > 0.85:
        reasons.append(f"Extremely positive sentiment (score: {sentiment:.2f}) — "
                       "genuine reviews are rarely this uniformly positive")
    if length < 10:
        reasons.append("Very short review — lacks the detail expected from genuine experience")
    if length > 150 and unique_ratio < 0.5:
        reasons.append("Long review with high repetition — potential keyword stuffing")

    # Model-confidence signal
    if fake_prob > 0.90:
        reasons.append("Model is highly confident this is fake based on overall language patterns")
    elif fake_prob > 0.75:
        reasons.append("Model detected multiple fake-review language patterns")

    if not reasons:
        reasons.append("Review shows minor signs of promotional language")

    return reasons

# ── prediction core ───────────────────────────────────────────────────────────
def predict_review(text: str, category: str = "product") -> dict:
    """
    Full pipeline: clean → features → model → explanation.
    Returns a dict with verdict, probability, reasons, suspicious words.
    """
    if not MODEL_READY:
        return {"error": "Model not loaded. Please run `python train_model.py` first."}

    text = text.strip()
    if len(text) < 5:
        return {"error": "Review text is too short to analyze."}

    # Feature extraction
    clean   = clean_text(text)
    X_tfidf = tfidf.transform([clean])
    ling    = linguistic_features(text)
    X_ling  = scaler.transform([ling])
    X       = hstack([X_tfidf, csr_matrix(X_ling)])

    # Prediction
    proba       = classifier.predict_proba(X)[0]
    fake_prob   = float(proba[1])
    genuine_prob = float(proba[0])
    verdict     = "Fake" if fake_prob >= 0.5 else "Genuine"
    confidence  = fake_prob if verdict == "Fake" else genuine_prob

    # Explanation
    suspicious = find_suspicious_words(text)
    reasons    = build_reasons(text, fake_prob, ling) if verdict == "Fake" else []
    if verdict == "Genuine" and genuine_prob < 0.80:
        reasons = ["Review has some promotional elements but overall appears genuine"]

    return {
        "verdict":         verdict,
        "fake_probability":  round(fake_prob * 100, 1),
        "genuine_probability": round(genuine_prob * 100, 1),
        "confidence":      round(confidence * 100, 1),
        "suspicious_words": suspicious,
        "reasons":         reasons,
        "category":        category,
        "review_length":   len(text.split()),
    }

# ── SQLite database ───────────────────────────────────────────────────────────
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exc):
    db = g.pop("db", None)
    if db:
        db.close()

def init_db():
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at  TEXT    NOT NULL,
            review      TEXT    NOT NULL,
            category    TEXT    DEFAULT 'product',
            verdict     TEXT    NOT NULL,
            fake_prob   REAL    NOT NULL,
            confidence  REAL    NOT NULL,
            reasons     TEXT,
            suspicious  TEXT,
            source      TEXT    DEFAULT 'single'
        )
    """)
    db.commit()
    db.close()

def save_analysis(review, category, result, source="single"):
    db = get_db()
    db.execute("""
        INSERT INTO analyses
            (created_at, review, category, verdict, fake_prob, confidence, reasons, suspicious, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.datetime.utcnow().isoformat(),
        review[:500],
        category,
        result["verdict"],
        result["fake_probability"],
        result["confidence"],
        json.dumps(result.get("reasons", [])),
        json.dumps(result.get("suspicious_words", [])),
        source,
    ))
    db.commit()

# ── page routes ───────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("home.html", model_ready=MODEL_READY)

@app.route("/analyze")
def analyze():
    return render_template("analyze.html", model_ready=MODEL_READY)

@app.route("/bulk")
def bulk():
    return render_template("bulk.html", model_ready=MODEL_READY)

@app.route("/history")
def history():
    return render_template("history.html", model_ready=MODEL_READY)

# ── API routes ────────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Single-review prediction endpoint."""
    data = request.get_json(silent=True) or {}
    review   = data.get("review", "").strip()
    category = data.get("category", "product")

    if not review:
        return jsonify({"error": "Review text is required."}), 400
    if len(review) > 5000:
        return jsonify({"error": "Review exceeds 5000 character limit."}), 400

    result = predict_review(review, category)
    if "error" in result:
        return jsonify(result), 500

    # Save to history
    try:
        save_analysis(review, category, result, source="single")
    except Exception:
        pass  # don't block response if DB write fails

    return jsonify(result)

@app.route("/api/bulk", methods=["POST"])
def api_bulk():
    """Bulk file (CSV or TXT) prediction endpoint."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".csv", ".txt"):
        return jsonify({"error": "Only .csv or .txt files are supported."}), 400

    content = file.read().decode("utf-8", errors="replace")
    reviews = []

    if ext == ".csv":
        reader = csv.DictReader(io.StringIO(content))
        fieldnames = [f.strip().lower() for f in (reader.fieldnames or [])]
        # Accept 'review', 'text', 'comment', 'Review' etc.
        col = next((f for f in fieldnames if "review" in f or "text" in f or "comment" in f), None)
        if col is None and fieldnames:
            col = fieldnames[0]
        for row in reader:
            if col:
                reviews.append(str(row.get(col, "")).strip())
    else:
        reviews = [ln.strip() for ln in content.splitlines() if ln.strip()]

    if not reviews:
        return jsonify({"error": "No reviews found in the file."}), 400
    if len(reviews) > 500:
        return jsonify({"error": "Maximum 500 reviews per bulk request."}), 400

    results = []
    for i, rev in enumerate(reviews):
        if not rev:
            continue
        res = predict_review(rev)
        if "error" not in res:
            try:
                save_analysis(rev, "bulk", res, source="bulk")
            except Exception:
                pass
            results.append({
                "index":    i + 1,
                "preview":  rev[:120] + ("…" if len(rev) > 120 else ""),
                "verdict":  res["verdict"],
                "confidence": res["confidence"],
                "fake_probability": res["fake_probability"],
            })

    total   = len(results)
    genuine = sum(1 for r in results if r["verdict"] == "Genuine")
    fake    = total - genuine

    return jsonify({
        "results":        results,
        "total":          total,
        "genuine_count":  genuine,
        "fake_count":     fake,
        "genuine_pct":    round(genuine / total * 100, 1) if total else 0,
        "fake_pct":       round(fake    / total * 100, 1) if total else 0,
    })

@app.route("/api/history")
def api_history():
    """Return the most recent 100 analyses."""
    db   = get_db()
    rows = db.execute("""
        SELECT id, created_at, review, category, verdict,
               fake_prob, confidence, reasons, suspicious, source
        FROM analyses
        ORDER BY id DESC LIMIT 100
    """).fetchall()

    items = []
    for r in rows:
        items.append({
            "id":         r["id"],
            "created_at": r["created_at"],
            "review":     r["review"][:120] + ("…" if len(r["review"]) > 120 else ""),
            "category":   r["category"],
            "verdict":    r["verdict"],
            "fake_prob":  r["fake_prob"],
            "confidence": r["confidence"],
            "reasons":    json.loads(r["reasons"] or "[]"),
            "suspicious": json.loads(r["suspicious"] or "[]"),
            "source":     r["source"],
        })
    return jsonify(items)

@app.route("/api/stats")
def api_stats():
    """Aggregate statistics for the dashboard."""
    db  = get_db()
    row = db.execute("""
        SELECT
            COUNT(*)                            AS total,
            SUM(CASE WHEN verdict='Fake' THEN 1 ELSE 0 END)    AS fake_count,
            SUM(CASE WHEN verdict='Genuine' THEN 1 ELSE 0 END) AS genuine_count,
            AVG(confidence)                     AS avg_confidence
        FROM analyses
    """).fetchone()

    total   = row["total"]          or 0
    fake    = row["fake_count"]     or 0
    genuine = row["genuine_count"]  or 0
    avg_conf = round(row["avg_confidence"] or 0, 1)

    # Top flagged reasons (parse JSON column)
    reason_rows = db.execute(
        "SELECT reasons FROM analyses WHERE verdict='Fake' LIMIT 200"
    ).fetchall()
    reason_counter = Counter()
    for rr in reason_rows:
        for r in json.loads(rr["reason"] if "reason" in rr.keys() else rr["reasons"] or "[]"):
            # Shorten to first sentence
            short = r.split("—")[0].split("(")[0].strip()[:60]
            reason_counter[short] += 1

    top_reasons = [{"reason": k, "count": v}
                   for k, v in reason_counter.most_common(5)]

    return jsonify({
        "total":          total,
        "fake_count":     fake,
        "genuine_count":  genuine,
        "fake_pct":       round(fake    / total * 100, 1) if total else 0,
        "genuine_pct":    round(genuine / total * 100, 1) if total else 0,
        "avg_confidence": avg_conf,
        "top_reasons":    top_reasons,
    })

# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    if not MODEL_READY:
        print("⚠️  Model not found. Run `python train_model.py` first, then restart.")
    else:
        print("✅  Model loaded successfully.")
    app.run(debug=True, port=5000)
