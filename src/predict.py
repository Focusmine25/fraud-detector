import joblib
import pandas as pd

model = joblib.load(
    "../models/fraud_model.pkl"
)

sample = pd.read_csv(
    "../data/creditcard.csv"
).iloc[[0]]

sample = sample.drop(
    "Class",
    axis=1
)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Fraud")
else:
    print("Legitimate")