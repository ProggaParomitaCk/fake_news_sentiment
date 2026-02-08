import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv("datasets/fake_news.csv")  
# columns: text,label

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(stop_words="english")
X_train_vec = tfidf.fit_transform(X_train)

model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# Save properly
with open("model_fake.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_fake.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("✅ Fake news model trained & saved")
