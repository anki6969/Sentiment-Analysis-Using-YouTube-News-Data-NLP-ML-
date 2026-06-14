import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_score, recall_score, f1_score, r2_score)
from wordcloud import WordCloud
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')
try:
    df = pd.read_csv("youtube_comments_fresh.csv")
    print("STEP 1: Data Loaded Successfully from CSV.")

    initial_count = len(df)
    df.drop_duplicates(subset=['text'], inplace=True)
    print(f"Data Cleaning: Removed {initial_count - len(df)} duplicate rows.")
    print(f"Total Unique Samples: {len(df)}")

    if len(df) < 50:
        print("\nWARNING: Your dataset is extremely small (<50).")
        print("Achieving 90% test accuracy without overfitting is statistically unstable on such small data.")
        print("Recommendation: Run 'get_youtube_data.py' to fetch ~200+ comments.")

except FileNotFoundError:
    print("\n" + "="*50)
    print("ERROR: 'youtube_comments_fresh.csv' NOT FOUND.")
    print("="*50)
    print("You have disabled synthetic data generation.")
    print("Please run 'get_youtube_data.py' first to scrape real data.")
    exit()
print("\n Data Inspection ---")
print("1. Head:\n", df.head())
print("\n2. Info:")
print(df.info())
print("\n3. Missing Values:\n", df.isnull().sum())
print("\n4. Description:\n", df.describe())
print("\n Data Processing & Feature Engineering ---")

def clean_text_robust(text):
    if not isinstance(text, str): return ""
    text = str(text).lower()
    emoji_map = {"😂": " happy ", "🤣": " happy ", "😭": " sad ", "❤": " love ", "😍": " love ",
                 "😡": " angry ", "👎": " bad ", "👍": " good ", "🔥": " awesome ", "💩": " crap "}
    for emoji, word in emoji_map.items():
        text = text.replace(emoji, word)
    text = re.sub(r"http\S+|www.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

df['clean_text'] = df['text'].apply(clean_text_robust)
df = df[df['clean_text'].str.len() > 3].copy()
sia = SentimentIntensityAnalyzer()

def get_consensus_label(text):
    v_score = sia.polarity_scores(text)['compound']
    b_score = TextBlob(text).sentiment.polarity

    if v_score > 0.05 and b_score > 0.05: return 1
    elif v_score < -0.05 and b_score < -0.05: return 0
    else: return -1

df['label'] = df['clean_text'].apply(get_consensus_label)
df_final = df[df['label'] != -1].copy()
print(f"Data after cleaning & filtering: {len(df_final)} samples")
print("\n EDA (Visualizations) ---")
plt.figure(figsize=(15, 4))
plt.subplot(1, 3, 1)
sns.countplot(x='label', data=df_final, palette='coolwarm', hue='label', legend=False)
plt.title("Distribution of Sentiments")

plt.subplot(1, 3, 2)
df_final['len'] = df_final['clean_text'].apply(lambda x: len(x.split()))
sns.histplot(df_final['len'], bins=20, kde=True, color='purple')
plt.title("Comment Length")

plt.subplot(1, 3, 3)
try:
    all_text = " ".join(df_final['clean_text'])
    wc = WordCloud(width=400, height=300, background_color='white').generate(all_text)
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title("Word Cloud")
except:
    plt.text(0.5, 0.5, "WordCloud Error", ha='center')
plt.tight_layout()
plt.show()
tfidf = TfidfVectorizer(max_features=600, min_df=5, ngram_range=(1,2), stop_words='english')
X = tfidf.fit_transform(df_final['clean_text'])
y = df_final['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
print(f"\n Split Data - Train: {X_train.shape}, Test: {X_test.shape}")
print("\n Training Model (Linear SVC) ---")
base_svc = LinearSVC(dual=True, max_iter=2000)
param_grid = {'estimator__C': [0.0001, 0.001, 0.01, 0.05, 0.1]}
grid = GridSearchCV(CalibratedClassifierCV(base_svc, cv=3), param_grid, cv=5)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print(f"Best Hyperparameters: {grid.best_params_}")
print("\n Testing & Overfitting Check ---")
y_pred_train = best_model.predict(X_train)
y_pred_test = best_model.predict(X_test)

train_acc = accuracy_score(y_train, y_pred_train)
test_acc = accuracy_score(y_test, y_pred_test)
print("\n The Enhanced AI Therapist (Novelty) ---")

def advanced_therapy(text):

    clean = clean_text_robust(text)
    vec = tfidf.transform([clean])

    pred = best_model.predict(vec)[0]
    prob = best_model.predict_proba(vec).max()
    sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"

    blob = TextBlob(text)
    subjectivity = blob.sentiment.subjectivity

    analysis_type = "Objective Statement" if subjectivity < 0.3 else "Personal Opinion"

    print(f"Comment: '{text}'")
    print(f" -> Analysis: {sentiment} ({prob*100:.1f}%) | Type: {analysis_type} (Subj: {subjectivity:.2f})")

    if sentiment == "NEGATIVE":
        if subjectivity > 0.7:
            print(" -> Therapist: You are expressing a strong personal feeling. Try using 'I feel' statements.")
        elif subjectivity < 0.3:
            print(" -> Therapist: You are stating negative things as facts. Are you sure they are objectively true?")
        else:
            print(" -> Therapist: A balanced critique. Can you offer a solution?")
    print("-" * 60)

samples = [
    "This video is trash and you are an idiot.",
    "The audio volume is objectively too low in the second half.",
    "I personally didn't enjoy the pacing, but good effort."
]
for s in samples: advanced_therapy(s)
print("\nStatistical Outcomes ---")
print(f"1. Training Accuracy: {train_acc:.4f}")
print(f"2. Testing Accuracy:  {test_acc:.4f}")

diff = abs(train_acc - test_acc)
print(f" (Difference: {diff:.4f})")

if diff <= 0.01:
    print("   -> Status: PERFECT (Difference <= 1%)")
elif train_acc > test_acc + 0.02:
    print("   -> Status: Overfitting detected (>2% gap)")
else:
    print("   -> Status: GOOD (Acceptable Variance)")

print(f"3. Precision: {precision_score(y_test, y_pred_test, zero_division=0):.4f}")
print(f"4. Recall:    {recall_score(y_test, y_pred_test, zero_division=0):.4f}")
print(f"5. F1 Score:  {f1_score(y_test, y_pred_test, zero_division=0):.4f}")
print(f"6. R2 Score:  {r2_score(y_test, y_pred_test):.4f}")

print("\n7. Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_test))
try:
    y_probs = best_model.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, y_probs)
    print(f"\nROC AUC Score: {roc:.4f}")
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={roc:.2f}")
    plt.plot([0,1],[0,1], 'k--')
    plt.title("ROC Curve")
    plt.legend()
    plt.show()
except:
    print("ROC Error: Requires both classes in test set.") 