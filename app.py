from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load models
fake_model = pickle.load(open("model_fake.pkl","rb"))
fake_tfidf = pickle.load(open("tfidf_fake.pkl","rb"))

sent_model = pickle.load(open("model_sentiment.pkl","rb"))
sent_tfidf = pickle.load(open("tfidf_sentiment.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]

    # Fake news prediction
    fake_vec = fake_tfidf.transform([news])
    fake_result = fake_model.predict(fake_vec)[0]

    if fake_result == 1:
        fake_output = "Fake News ❌"
    else:
        fake_output = "Real News ✅"

    # Sentiment prediction
    sent_vec = sent_tfidf.transform([news])
    sentiment = sent_model.predict(sent_vec)[0]

    return render_template(
        "index.html",
        fake=fake_output,
        sentiment=sentiment
    )

if __name__ == "__main__":
    app.run(debug=True)
