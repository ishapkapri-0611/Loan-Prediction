import pandas as pd
df= pd.read_csv('data/train.csv')
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())


import matplotlib.pyplot as plt
import seaborn as sns


sns.countplot(x='Loan_Status',data=df)
plt.savefig('image/loan_status.png')
plt.close()


sns.boxplot(x='Loan_Status',y='ApplicantIncome',data=df)
plt.savefig('image/applicant_income.png')
plt.close()


sns.countplot(x='Loan_Status',hue='Credit_History',data=df)
plt.savefig('image/credit_history.png')
plt.close()


df['Credit_History'].fillna(df['Credit_History'].mean(),inplace=True)
df['Gender'].fillna(df['Gender'].mode()[0],inplace=True)
print(df.isnull().sum())
