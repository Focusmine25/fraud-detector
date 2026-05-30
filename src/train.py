import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from preprocess import load_data


X_train, X_test, y_train, y_test = load_data(
    "../data/creditcard.csv"
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(classification_report(
    y_test,
    predictions
))

cm = confusion_matrix(
    y_test,
    predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

display.plot()
plt.show()

joblib.dump(
    model,
    "../models/fraud_model.pkl"
)

print("Model saved.")