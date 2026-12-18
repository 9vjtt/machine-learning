import zipfile
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load emails.csv directly from emails.csv.zip
zip_path = "emails.csv.zip"
with zipfile.ZipFile(zip_path, "r") as z:
    csv_name = z.namelist()[0]  # "emails.csv"
    print(f"Loading '{csv_name}' from '{zip_path}'...")
    with z.open(csv_name) as f:
        df = pd.read_csv(f)

print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns preview: {list(df.columns[:6])} ...\n")

# 2. Detect dataset format & prepare features (X) and target (y)
cols_lower = {c.lower(): c for c in df.columns}

if "prediction" in cols_lower:
    # Format A: Pre-tokenized word-count matrix (e.g., Email No., word counts..., Prediction)
    target_col = cols_lower["prediction"]
    drop_cols = [target_col]
    if "email no." in cols_lower:
        drop_cols.append(cols_lower["email no."])

    X = df.drop(columns=drop_cols)
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    is_text_format = False
    print("Detected format: Pre-tokenized word-count matrix.")
else:
    # Format B: Raw email text (e.g., text/spam or message/label)
    text_col = next((cols_lower[k] for k in ["text", "message", "email", "body", "v2"] if k in cols_lower), df.columns[0])
    target_col = next((cols_lower[k] for k in ["spam", "label", "target", "category", "v1"] if k in cols_lower), df.columns[1])

    df = df[[text_col, target_col]].dropna()
    X_raw = df[text_col].astype(str)
    y = df[target_col]
    if y.dtype == object:
        y = y.str.lower().str.strip().map({"ham": 0, "not spam": 0, "0": 0, "spam": 1, "1": 1})

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=10000)
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)
    is_text_format = True
    print(f"Detected format: Raw text (text='{text_col}', target='{target_col}').")

# 3. Model Training & Comparison
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Support Vector Machine (SVM)": LinearSVC(random_state=42, max_iter=5000),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
}

print("\n=== Model Performance Comparison ===")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print(f"\nModel: {name}")
    print(f"  Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"  Precision: {precision_score(y_test, preds, zero_division=0):.4f}")
    print(f"  Recall   : {recall_score(y_test, preds, zero_division=0):.4f}")
    print(f"  F1-Score : {f1_score(y_test, preds, zero_division=0):.4f}")

# 4. Live Prediction Demo (runs for raw-text format)
if is_text_format:
    best_model = models["Multinomial Naive Bayes"]
    sample_emails = [
        "Hi Navjot, please review the updated grading rubric for Saturday's session.",
        "FREE CASH PRIZE! Claim your $5,000 bonus immediately by clicking this link!",
    ]
    sample_preds = best_model.predict(vectorizer.transform(sample_emails))
    print("\n=== Live Prediction Demo ===")
    for text, pred in zip(sample_emails, sample_preds):
        label = "SPAM" if pred == 1 else "HAM (Legitimate)"
        print(f"[{label}] -> {text}")