import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv('loan_cleaned.csv')

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

probs = model.predict_proba(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nFeature Importance:")
for feature, importance in zip(X.columns, model.feature_importances_):
    print(f"{feature}: {importance:.4f}")

new_applicant = pd.DataFrame({
    'Gender': [1], 'Married': [1], 'Dependents': [0],
    'Education': [0], 'Self_Employed': [0], 'ApplicantIncome': [5000],
    'CoapplicantIncome': [2000], 'LoanAmount': [150],
    'Loan_Amount_Term': [360], 'Credit_History': [1],
    'Property_Area': [2]
})
pred = model.predict(new_applicant)
print("\nNew Applicant Prediction:")
print("Approved" if pred[0] == 1 else "Rejected")