from flask import Flask, render_template, request
import pickle
import nltk

nltk.download('punkt')

app = Flask(__name__)

# Load model and vectorizer
model, vectorizer = pickle.load(open("disease_pred.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    user_input = request.form["symptoms"]

    # Convert text to numerical features
    transformed_input = vectorizer.transform([user_input])

    prediction = model.predict(transformed_input)

    return render_template("index.html",
                           prediction_text=f"Predicted Disease: {prediction[0]}")

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

