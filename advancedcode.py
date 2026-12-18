import re
import warnings
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt
import seaborn as sns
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



sns.set_theme(style="whitegrid")

# Chart 1: Overall Sentiment Distribution
plt.figure(figsize=(6, 4))
order = ["Positive", "Neutral", "Negative"]
colors = ["#2ecc71", "#95a5a6", "#e74c3c"]
counts = df["sentiment"].value_counts().reindex(order, fill_value=0)
bars = plt.bar(order, counts.values, color=colors, edgecolor="black", linewidth=0.6)
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, h + 12, f"{int(h)} ({h/len(df):.1%})",
             ha="center", fontsize=9, fontweight="bold")
plt.title("Instagram Comment Sentiment Distribution (n=1,000)", fontweight="bold")
plt.ylabel("Number of Comments")
plt.ylim(0, counts.max() * 1.18)
plt.tight_layout()
plt.savefig("1_sentiment_distribution.png", dpi=200)
plt.close()

# Chart 2: Average Likes & Replies by Sentiment (The "Viral Complaint" Signal)
eng = df.groupby("sentiment")[["likes_number", "replies_number"]].mean().reindex(order)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
sns.barplot(x=eng.index, y=eng["likes_number"], palette=colors, ax=axes[0])
axes[0].set_title("Average Likes by Sentiment", fontweight="bold")
axes[0].set_ylabel("Avg Likes")
for i, v in enumerate(eng["likes_number"]):
    axes[0].text(i, v + 1, f"{v:.2f}", ha="center", fontweight="bold")

sns.barplot(x=eng.index, y=eng["replies_number"], palette=colors, ax=axes[1])
axes[1].set_title("Average Replies by Sentiment", fontweight="bold")
axes[1].set_ylabel("Avg Replies")
for i, v in enumerate(eng["replies_number"]):
    axes[1].text(i, v + 0.04, f"{v:.2f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("2_engagement_by_sentiment.png", dpi=200)
plt.close()

# Chart 3: Model Performance Comparison (LogReg vs LinearSVC)
metrics_data = []
trained_preds = {}
for name, model in models.items():
    preds = model.predict(X_test_vec)
    trained_preds[name] = preds
    metrics_data.append({
        "Model": "LogReg" if "Logistic" in name else "LinearSVC",
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, preds, average="weighted", zero_division=0),
        "F1-Score": f1_score(y_test, preds, average="weighted", zero_division=0),
    })

metrics_df = pd.DataFrame(metrics_data).melt(id_vars="Model", var_name="Metric", value_name="Score")
plt.figure(figsize=(7, 4.2))
ax = sns.barplot(data=metrics_df, x="Metric", y="Score", hue="Model", palette=["#3498db", "#1abc9c"])
plt.title("TF-IDF Model Comparison: Logistic Regression vs. LinearSVC", fontweight="bold")
plt.ylim(0.70, 0.95)
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8)
plt.legend(title="Model")
plt.tight_layout()
plt.savefig("3_model_comparison.png", dpi=200)
plt.close()

# Chart 4: Side-by-Side Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
labels = ["Negative", "Neutral", "Positive"]
for ax, (name, preds) in zip(axes, trained_preds.items()):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    short_name = "Logistic Regression" if "Logistic" in name else "LinearSVC (Winner)"
    ax.set_title(f"{short_name}\nConfusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("4_confusion_matrices.png", dpi=200)
plt.close()

print("\nSaved 4 presentation charts to the current folder!")
