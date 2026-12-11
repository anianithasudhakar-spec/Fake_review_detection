# 🔍 Fake Review Detector

An AI-powered web application that classifies online reviews as **Genuine** or **Fake** using machine learning and linguistic analysis — and explains *why*.

---

## ✨ Features

| Feature | Detail |
|---|---|
| **ML Model** | TF-IDF (unigrams + bigrams) + Logistic Regression |
| **Linguistic cues** | Sentiment score, ALL-CAPS ratio, exclamation count, repetition, promotional phrases |
| **Explainability** | Suspicious words highlighted · "Why flagged" reasons list |
| **Single review** | Paste any review, get instant verdict + confidence % |
| **Bulk analysis** | Upload CSV / TXT → download results CSV |
| **History dashboard** | SQLite storage · pie chart · top flagged reasons |
| **Responsive UI** | Mobile-friendly, card-based, green/red colour coding |

---

## 🗂️ Project Structure

```
fake-review-detector/
├── app.py                  # Flask app + API endpoints
├── train_model.py          # ML pipeline: clean → features → train → save
├── requirements.txt        # Python dependencies
├── reviews.db              # SQLite database (auto-created on first run)
│
├── data/
│   └── fake_reviews_sample.csv   # Labeled training data (50 samples)
│
├── model/                  # Saved model artefacts (after training)
│   ├── tfidf.pkl
│   ├── scaler.pkl
│   ├── classifier.pkl
│   └── meta.json
│
├── templates/
│   ├── home.html
│   ├── analyze.html
│   ├── bulk.html
│   └── history.html
│
└── static/
    ├── css/style.css
    └── js/
        ├── main.js
        ├── analyze.js
        ├── bulk.js
        └── history.js
```

---

## 🚀 Setup & Run

### 1 — Clone / navigate to project folder

```bash
cd "fake review detection 29-11"
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Train the ML model

```bash
python train_model.py
```

Expected output:
```
Loading dataset …
  Samples: 54 | Fake: 23 | Genuine: 31
Training Logistic Regression …

Test Accuracy: 0.900
Classification Report:
              precision    recall  f1-score   support
     Genuine       0.90      0.90      0.90         5
        Fake        ...
5-fold CV Accuracy: 0.879 ± 0.063

Saving model artefacts …
  Saved: model/tfidf.pkl, model/scaler.pkl, model/classifier.pkl, model/meta.json

Training complete! Run `python app.py` to start the web server.
```

> **Note:** To improve accuracy, replace `data/fake_reviews_sample.csv` with a larger dataset (e.g. the [Kaggle Fake Reviews Dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset)) keeping the same `label,review,category` column format.

### 5 — Start the web server

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## 🌐 Pages

| URL | Description |
|---|---|
| `/` | Home — hero, features, how-it-works |
| `/analyze` | Single review analysis |
| `/bulk` | CSV / TXT bulk upload |
| `/history` | Dashboard with pie chart and history table |

## 🔌 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/predict` | `POST` | Single review prediction |
| `/api/bulk` | `POST` | Bulk file upload (multipart) |
| `/api/history` | `GET` | Last 100 analyses |
| `/api/stats` | `GET` | Aggregate statistics |

### POST `/api/predict`

**Request**
```json
{
  "review": "This is AMAZING!! Best product ever!! Must buy!!",
  "category": "product"
}
```

**Response**
```json
{
  "verdict": "Fake",
  "fake_probability": 93.4,
  "genuine_probability": 6.6,
  "confidence": 93.4,
  "suspicious_words": ["amazing", "best ever", "must buy"],
  "reasons": [
    "Contains 3 exaggerated or promotional phrase(s)",
    "Unusually high exclamation mark count (3)",
    "Extremely positive sentiment (score: 0.91)"
  ],
  "category": "product",
  "review_length": 9
}
```

### POST `/api/bulk`

Upload a `.csv` (with a `review` column) or `.txt` (one review per line) file.

```bash
curl -F "file=@reviews.csv" http://127.0.0.1:5000/api/bulk
```

---

## 🧠 ML Pipeline Details

```
Raw Text
  │
  ▼
clean_text()          # lowercase → remove URLs/punct → drop stopwords → lemmatize
  │
  ├─► TfidfVectorizer  (1,2)-grams · 5000 features · sublinear TF
  │
  └─► linguistic_features()
        0  VADER sentiment compound score
        1  Review length (words)
        2  Unique-word ratio  (low = repetition)
        3  Exclamation count
        4  ALL-CAPS word ratio
        5  Promotional-phrase hit count
        6  Words repeated ≥ 3 times
        7  Question-mark count
        8  Average word length
  │
  ▼
hstack(TF-IDF sparse, StandardScaled linguistic dense)
  │
  ▼
LogisticRegression(C=1.0, class_weight='balanced', solver='lbfgs')
  │
  ▼
Verdict + Probability + Explanation
```

**Explainability** is derived from:
1. **Top positive TF-IDF coefficients** — terms the model weights most heavily toward "Fake"
2. **Rule-based thresholds** — each linguistic cue generates a human-readable reason when it exceeds its threshold

---

## 🛠️ Using a Larger Dataset

Replace the sample CSV with a bigger dataset:

1. Download from Kaggle: [Fake Reviews Dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset)
2. Ensure columns: `label` (`fake`/`genuine` or `1`/`0`), `review`, `category`
3. Save as `data/fake_reviews_sample.csv`
4. Re-run `python train_model.py`

---

## 🐛 Troubleshooting

| Issue | Fix |
|---|---|
| `Model not loaded` warning | Run `python train_model.py` before `python app.py` |
| NLTK download errors | Run `python -c "import nltk; nltk.download('all')"` |
| Port 5000 in use | Change `app.run(port=5001)` in `app.py` |
| `ModuleNotFoundError` | Ensure venv is activated and `pip install -r requirements.txt` ran |

---

## 🤝 Credits

Built with **Flask**, **scikit-learn**, **NLTK**, **Chart.js** and ❤️
