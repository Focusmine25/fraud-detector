import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("../data/creditcard.csv")

# Show first rows
print(df.head())

# Count transactions
df["Class"].value_counts().plot(kind="bar")

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Class")
plt.ylabel("Count")

plt.show()