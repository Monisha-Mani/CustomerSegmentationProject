from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    income = float(request.form["income"])
    score = float(request.form["score"])

    data = np.array([[income, score]])
    cluster = model.predict(data)[0]

    return render_template("index.html", prediction=cluster)

if __name__ == "__main__":
    app.run(debug=True)