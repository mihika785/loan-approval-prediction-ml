import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('loan_cleaned.csv')

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y = df['Loan_Status']

predictions = model.predict(X_test)

probs = model.predict_proba(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nX_test (first 5):")
print(X_test[:5])

print("\ny_test Actual (first 5):")
print(y_test.values[:5])

print("\nPredictions (first 5):")
print(predictions[:5])

print("\nProbabilities (first 5):")
print(probs[:5])