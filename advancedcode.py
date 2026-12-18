import re
import warnings
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

warnings.filterwarnings("ignore")
nltk.download("vader_lexicon", quiet=True)

# 1. Load Instagram Dataset
csv_path = "Instagram-datasets.csv"
df = pd.read_csv(csv_path)
df["comment"] = df["comment"].astype(str).fillna("")
print(f"Loaded {len(df)} Instagram comments across {df['post_user'].nunique()} accounts.")

# 2. Light Cleaning (preserve emojis & punctuation for VADER)
def clean_comment(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_comment"] = df["comment"].apply(clean_comment)

# 3. Sentiment Labeling via NLTK VADER (Fast, Zero-PyTorch)
sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = sia.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive", score
    elif score <= -0.05:
        return "Negative", score
    else:
        return "Neutral", score

results = df["clean_comment"].apply(get_sentiment)
df["sentiment"] = [r[0] for r in results]
df["compound_score"] = [round(r[1], 4) for r in results]

label_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
df["target"] = df["sentiment"].map(label_map)

# Save labeled dataset
output_file = "instagram_sentiment_output.csv"
df.to_csv(output_file, index=False)
print(f"Saved labeled dataset to '{output_file}'\n")

# 4. Brand Monitoring Summary
print("=== Overall Sentiment Distribution ===")
dist = df["sentiment"].value_counts()
for label in ["Positive", "Neutral", "Negative"]:
    count = dist.get(label, 0)
    print(f"  {label:<8}: {count:>4} ({count/len(df):.1%})")

print("\n=== Average Likes & Replies by Sentiment ===")
print(df.groupby("sentiment")[["likes_number", "replies_number"]].mean().round(2))

print("\n=== Top 5 Accounts by Comment Volume & Sentiment ===")
top_users = df["post_user"].value_counts().head(5).index
print(pd.crosstab(df[df["post_user"].isin(top_users)]["post_user"], df["sentiment"]))

# 5. Train & Compare Classical ML Models (TF-IDF + LogReg vs SVM)
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_comment"], df["target"], test_size=0.20, random_state=42, stratify=df["target"]
)

tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=8000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Support Vector Machine (LinearSVC)": LinearSVC(random_state=42)
}

print("\n=== Model Performance Comparison (TF-IDF Features) ===")
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)
    print(f"\nModel: {name}")
    print(f"  Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"  Precision: {precision_score(y_test, preds, average='weighted', zero_division=0):.4f}")
    print(f"  Recall   : {recall_score(y_test, preds, average='weighted', zero_division=0):.4f}")
    print(f"  F1-Score : {f1_score(y_test, preds, average='weighted', zero_division=0):.4f}")
    print("  Confusion Matrix [Neg, Neu, Pos]:\n", confusion_matrix(y_test, preds))