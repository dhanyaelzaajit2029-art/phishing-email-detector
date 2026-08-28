# 🛡️ Phishing Email Detection System with Scikit-learn & Streamlit

An end-to-end Machine Learning cybersecurity application that analyzes emails and classifies them as **Phishing (🔴)** or **Safe (🟢)**. The system combines Natural Language Processing (**TF-IDF unigram & bigram vectorization**) with **handcrafted domain-specific structural and lexical feature engineering** (URL shorteners, IP address host detection, high-risk TLDs, urgency coercion metrics, case ratios, and HTML pattern checks).

---

## 📌 Features

- **Multi-Modal Feature Extraction**:
  - **NLP TF-IDF Vectorization**: Analyzes token vocabulary with sublinear term-frequency scaling.
  - **URL & Domain Risk Analysis**: Identifies raw IPv4 addresses, URL shorteners (e.g. `bit.ly`, `tinyurl.com`), and suspicious high-risk TLDs (`.xyz`, `.top`, `.click`, `.loan`, `.work`, etc.).
  - **Urgency & Coercion Detection**: Detects artificial urgency triggers (*"within 24 hours"*, *"account suspended"*, *"action required"*).
  - **Financial & Scam Keywords**: Flags payment coercion, fake invoices, cryptocurrency airdrops, and credential harvesting phrases.
  - **Structural & Stylistic Indicators**: Computes uppercase ratios, exclamation frequencies, special character ratios, word counts, and HTML tag anomalies.
- **Scikit-Learn Machine Learning Pipeline**:
  - Modular Scikit-Learn `Pipeline` and `FeatureUnion`.
  - Supports **Random Forest**, **Logistic Regression**, and **Gradient Boosting**.
  - Calibrated probability estimates for confidence scoring.
  - 5-Fold Stratified Cross-Validation and unseen test set evaluation.
- **Interactive Streamlit Web Dashboard**:
  - **Email Analyzer**: Instant classification, confidence meter, risk level badges, and explainable feature breakdowns.
  - **Preset Email Templates**: Ready-to-test real-world attack scenarios (Banking scam, Netflix billing issue, Crypto giveaway, Meeting invite, Amazon receipt).
  - **Model Performance Tab**: Live confusion matrix, precision/recall metrics, and classification reports.
  - **Dataset Management & Retraining**: Upload custom CSVs and retrain models on the fly.
  - **Security Defense Guide**: Educational tips for recognizing social engineering.
- **CLI & Scriptable API**:
  - Standalone command-line prediction via `python src/predict.py`.
  - Comprehensive Pytest test suite.

---

## 📂 Project Structure

```
phishing-email-detector/
├── data/
│   ├── emails.csv                  # Curated dataset of phishing & safe emails
│   └── generate_dataset.py         # Dataset generator & curation script
├── models/
│   ├── phishing_detector_model.joblib # Serialized Scikit-learn model pipeline
│   ├── metrics.json                # Evaluated test metrics & confusion matrix
│   └── confusion_matrix.png        # High-resolution confusion matrix plot
├── src/
│   ├── __init__.py                 # Package initialization
│   ├── preprocessing.py            # Text normalization, URL & label extractors
│   ├── feature_extraction.py       # Custom Scikit-learn transformer & FeatureUnion
│   ├── train.py                    # Model training, cross-validation & evaluation
│   └── predict.py                  # Inference engine & explainability module
├── tests/
│   └── test_pipeline.py            # Automated Pytest unit test suite
├── app.py                          # Modern Streamlit Web Application
├── requirements.txt                # Python package dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Comprehensive documentation
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
| :--- | :--- |
| **Python 3.10+** | Core programming language |
| **Scikit-Learn** | Machine Learning algorithms, Pipeline, FeatureUnion, TF-IDF |
| **Streamlit** | Interactive modern web user interface |
| **Pandas & NumPy** | Data manipulation, matrix operations, and feature preprocessing |
| **Matplotlib & Seaborn** | High-resolution confusion matrix plotting |
| **Joblib** | Efficient model pipeline serialization |
| **Pytest** | Automated unit and integration testing |

---

## 💾 Dataset Specifications

The project includes an out-of-the-box dataset in `data/emails.csv`.

### Supported CSV Formats

The system includes flexible auto-detection that accepts CSVs with various column names:
- **Text Columns**: `text`, `email`, `body`, `message`, `content`, `Email Text`
- **Label Columns**: `label`, `class`, `target`, `category`, `is_phishing`, `spam`
- **Label Values**:
  - **Phishing (1)**: `phishing`, `phish`, `spam`, `malicious`, `bad`, `1`, `True`
  - **Safe (0)**: `safe`, `legit`, `legitimate`, `ham`, `normal`, `good`, `0`, `False`

To generate or refresh the dataset:
```bash
python data/generate_dataset.py
```

---

## 🚀 Quickstart & Installation

### 1. Clone & Navigate to Project

```bash
cd C:\Users\dhany\.gemini\antigravity\scratch\phishing-email-detector
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Model Training & Evaluation

Train the Scikit-learn classification pipeline, perform 5-fold cross-validation, evaluate on the test split, and generate the confusion matrix plot:

```bash
python src/train.py
```

### Optional Arguments:

```bash
python src/train.py \
  --data data/emails.csv \
  --model_type random_forest \
  --random_state 42 \
  --model_out models/phishing_detector_model.joblib
```

### Example Training Output:

```
==================================================
           MODEL EVALUATION SUMMARY
==================================================
Accuracy:  98.44%
Precision: 98.41%
Recall:    98.41%
F1-Score:  98.41%
ROC-AUC:   99.85%

Confusion Matrix:
 [[TN=63  FP=1],
  [FN=1   TP=63]]
==================================================
```

---

## 🔍 Command-Line Inference

Analyze any email directly from the terminal:

```bash
python src/predict.py --text "URGENT: Your Wells Fargo account is locked. Verify password at http://192.168.1.50/wells-security within 24 hours!"
```

### Example Output:

```
============================================================
  PREDICTION RESULT: 🔴 [PHISHING DETECTED]
============================================================
  Confidence:     98.8%
  Risk Level:     CRITICAL RISK
  Phishing Prob:  98.8%
------------------------------------------------------------
  Detected Indicators & Key Factors:
   • Contains raw IP address in URL links (common phishing evasion technique).
   • Contains 2 suspicious phishing phrase(s): 'account locked', 'verify password'.
   • Uses artificial urgency coercion tactics: 'urgent', 'within 24 hours'.
   • High uppercase letter ratio (14.2%).
------------------------------------------------------------
  Structural Statistics:
   • Length: 128 chars, 18 words
   • Total URLs: 1 (IPs: 1, Shortened: 0)
   • Phishing Keywords: 2 | Urgency Keywords: 2
   • Exclamations: 1 | Uppercase Ratio: 14.2%
============================================================
```

---

## 🌐 Launching the Streamlit Web App

Start the interactive web dashboard:

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

### Web Dashboard Highlights:
- **Email Analyzer Tab**: Choose presets or type custom emails, see instant 🟢/🔴 verdicts, confidence gauges, and deep feature breakdowns.
- **Model Performance Tab**: Live view of test accuracy, F1-scores, confusion matrix heatmap, and classification report.
- **Dataset & Retrain Tab**: Inspect dataset distribution, upload custom CSVs, and retrain models with Random Forest, Logistic Regression, or Gradient Boosting.
- **Phishing Defense Guide**: Security recommendations to identify social engineering.

---

## 🧪 Running Automated Tests

Run the test suite using `pytest`:

```bash
python -m pytest tests/ -v
```

---

## 📊 Evaluation Metrics Explained

- **Accuracy**: Overall proportion of correctly identified emails out of all predictions.
- **Precision**: Proportion of emails flagged as phishing that were actually phishing ($\frac{TP}{TP + FP}$). Critical for minimizing false alarms.
- **Recall**: Proportion of actual phishing emails caught by the model ($\frac{TP}{TP + FN}$). Critical for ensuring malicious emails are not missed.
- **F1-Score**: Harmonic mean of Precision and Recall ($\frac{2 \times Precision \times Recall}{Precision + Recall}$), providing a balanced measure.
- **Confusion Matrix**:
  - **True Negatives (TN)**: Legitimate emails correctly identified as Safe.
  - **False Positives (FP)**: Legitimate emails incorrectly flagged as Phishing.
  - **False Negatives (FN)**: Phishing emails missed and incorrectly marked as Safe.
  - **True Positives (TP)**: Phishing emails correctly caught.

---

## 🔒 Security Best Practices

1. **Check the Sender & URL Domain**: Always verify the actual email domain, not just the display name.
2. **Never Click Unsolicited Password Reset Links**: Navigate directly to the official service website.
3. **Beware of Artificial Urgency**: Attackers frequently use urgency to prevent careful scrutiny.
4. **Use Multi-Factor Authentication (MFA)**: Always enable MFA to mitigate credential theft.

---

## 📄 License
This project is open-source and available under the MIT License.
