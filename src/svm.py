import pandas as pd
df= pd.read_csv('data/train.csv')

# create a new feature: TotalIncome
df['TotalIncome'] = ( df['ApplicantIncome'] + df['CoapplicantIncome'])

# drop columns
df.drop(columns=['Loan_ID'],inplace=True)
df.drop( columns=[ 'ApplicantIncome','CoapplicantIncome'],inplace=True)

df['Dependents'].fillna('0',inplace=True)
df['Dependents']=df['Dependents'].str.replace('3+','3',regex=False).astype(int)

# fill missing values
df['Credit_History'].fillna(df['Credit_History'].mean(),inplace=True)
df['LoanAmount'].fillna(df['LoanAmount'].mean(),inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mean(),inplace=True)
df['Gender'].fillna(df['Gender'].mode()[0],inplace=True)
df['Married'].fillna(df['Married'].mode()[0],inplace=True)
df['Education'].fillna(df['Education'].mode()[0],inplace=True)
df['Self_Employed'].fillna(df['Self_Employed'].mode()[0],inplace=True)
df['Property_Area'].fillna(df['Property_Area'].mode()[0],inplace=True)
print(df.isnull().sum())

# encode categorical variables
from sklearn.preprocessing import LabelEncoder
le= LabelEncoder()
df['Gender']=le.fit_transform(df['Gender'])
df['Loan_Status']=le.fit_transform(df['Loan_Status'])
df['Married']=le.fit_transform(df['Married'])
df['Education']=le.fit_transform(df['Education'])
df['Self_Employed']=le.fit_transform(df['Self_Employed'])
df =pd.get_dummies(df,columns=['Property_Area'],drop_first=True)
print(df.info())
print(df.head())

# split the dataset
from sklearn.model_selection import train_test_split
X = df.drop(columns=['Loan_Status'],axis=1)
y = df['Loan_Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# scale the features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# train the model
from sklearn.svm import SVC
model = SVC(C=.5,kernel='rbf',gamma='scale',probability=True)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
# evaluate the model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
precision = precision_score(y_test, y_pred)
print(f'Precision: {precision}')
recall = recall_score(y_test, y_pred)
print(f'Recall: {recall}')
f1 = f1_score(y_test, y_pred)
print(f'F1 Score: {f1}')
cm = confusion_matrix(y_test, y_pred)
print(f'Confusion Matrix:\n{cm}')
y_prob = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_prob)
print(f'ROC AUC Score: {roc_auc}')
