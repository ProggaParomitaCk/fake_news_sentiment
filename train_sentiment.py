import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

data = pd.read_csv("datasets/sentiment.csv")


# 🔍 Self-check
print(data["sentiment"].value_counts())

tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(data["text"])
y = data["sentiment"]


X = data["text"]
y = data["sentiment"]

# ✅ Train-test split (MUST)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(stop_words="english")
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

model = LogisticRegression(max_iter=500, class_weight="balanced")
model.fit(X_train_vec, y_train)

print("Train accuracy:", model.score(X_train_vec, y_train))
print("Test accuracy:", model.score(X_test_vec, y_test))

pickle.dump(model, open("model_sentiment.pkl","wb"))
pickle.dump(tfidf, open("tfidf_sentiment.pkl","wb"))

print("✅ Sentiment model trained & saved")

