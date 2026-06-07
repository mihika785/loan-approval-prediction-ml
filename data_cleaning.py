import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('Loan-Approval-Prediction.csv')

print("Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median())

df.drop('Loan_ID', axis=1, inplace=True)

le = LabelEncoder()
for col in ['Gender','Married','Dependents','Education','Self_Employed','Property_Area','Loan_Status']:
    df[col] = le.fit_transform(df[col])

print("\nAfter Cleaning:")
print(df.isnull().sum())
print("\nSample:")
print(df.head())

df.to_csv('loan_cleaned.csv', index=False)
print("\nloan_cleaned.csv saved!")

print("\nMissing after cleaning:")
print(df.isnull().sum())