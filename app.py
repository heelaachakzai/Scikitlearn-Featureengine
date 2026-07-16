from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained pipeline
model = joblib.load("churn_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "gender": [request.form["gender"]],
        "SeniorCitizen": [int(request.form["SeniorCitizen"])],
        "Partner": [request.form["Partner"]],
        "Dependents": [request.form["Dependents"]],
        "tenure": [int(request.form["tenure"])],
        "PhoneService": [request.form["PhoneService"]],
        "MultipleLines": [request.form["MultipleLines"]],
        "InternetService": [request.form["InternetService"]],
        "OnlineSecurity": [request.form["OnlineSecurity"]],
        "OnlineBackup": [request.form["OnlineBackup"]],
        "DeviceProtection": [request.form["DeviceProtection"]],
        "TechSupport": [request.form["TechSupport"]],
        "StreamingTV": [request.form["StreamingTV"]],
        "StreamingMovies": [request.form["StreamingMovies"]],
        "Contract": [request.form["Contract"]],
        "PaperlessBilling": [request.form["PaperlessBilling"]],
        "PaymentMethod": [request.form["PaymentMethod"]],
        "MonthlyCharges": [float(request.form["MonthlyCharges"])],
        "TotalCharges": [float(request.form["TotalCharges"])]
    }

    input_df = pd.DataFrame(data)

    prediction = model.predict(input_df)[0]

    # Convert prediction for HTML
    if prediction in [1, "Yes", "yes", True]:
        prediction = 1
    else:
        prediction = 0

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)