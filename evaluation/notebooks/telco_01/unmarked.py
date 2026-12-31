# CUSTOMER CHURN PREDICTION, by bhartiprasad17 on Kaggle, version 11, licence Apache 2.0
# https://www.kaggle.com/code/bhartiprasad17/customer-churn-prediction
# UNMARKED version: the notebook's code word for word, except for these edits:
#   - file path
#   - random_state=0 in clf1 and clf3 of the voting classifier (cell 128), where it was missing
#   - removed: all plots, and the imports of missingno, matplotlib, seaborn, plotly, xgboost and catboost
#   - removed: the random forest (cells 106 to 109), an unused model whose max_features = "auto"
#     is not allowed in either version (rule 7)
#   - removed: warnings.filterwarnings('ignore'), so that warnings can be seen
#   - removed: a space at the start of cell 58, which Jupyter accepts but plain Python does not
#   - added at the end: the final predictions are saved to the file named on the command line
# Run it from the project folder.

import pandas as pd
import numpy as np


from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn import metrics
from sklearn.metrics import roc_curve
from sklearn.metrics import recall_score, confusion_matrix, precision_score, f1_score, accuracy_score, classification_report


#loading data
df = pd.read_csv('evaluation/notebooks/telco_01/data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


df.head()


df.shape


df.info()


df.columns.values


df.dtypes


df = df.drop(['customerID'], axis = 1)
df.head()


df['TotalCharges'] = pd.to_numeric(df.TotalCharges, errors='coerce')
df.isnull().sum()


df[np.isnan(df['TotalCharges'])]


df[df['tenure'] == 0].index


df.drop(labels=df[df['tenure'] == 0].index, axis=0, inplace=True)
df[df['tenure'] == 0].index


df.fillna(df["TotalCharges"].mean())


df.isnull().sum()


df["SeniorCitizen"]= df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df.head()


df["InternetService"].describe(include=['object', 'bool'])


numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
df[numerical_cols].describe()


df["Churn"][df["Churn"]=="No"].groupby(by=df["gender"]).count()


df["Churn"][df["Churn"]=="Yes"].groupby(by=df["gender"]).count()


df["InternetService"].unique()


df[df["gender"]=="Male"][["InternetService", "Churn"]].value_counts()


df[df["gender"]=="Female"][["InternetService", "Churn"]].value_counts()



corr = df.apply(lambda x: pd.factorize(x)[0]).corr()

mask = np.triu(np.ones_like(corr, dtype=bool))



def object_to_int(dataframe_series):
    if dataframe_series.dtype=='object':
        dataframe_series = LabelEncoder().fit_transform(dataframe_series)
    return dataframe_series


df = df.apply(lambda x: object_to_int(x))
df.head()


df.corr()['Churn'].sort_values(ascending = False)


X = df.drop(columns = ['Churn'])
y = df['Churn'].values


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.30, random_state = 40, stratify=y)


num_cols = ["tenure", 'MonthlyCharges', 'TotalCharges']


df_std = pd.DataFrame(StandardScaler().fit_transform(df[num_cols].astype('float64')),
                       columns=num_cols)


# Divide the columns into 3 categories, one ofor standardisation, one for label encoding and one for one hot encoding

cat_cols_ohe =['PaymentMethod', 'Contract', 'InternetService'] # those that need one-hot encoding
cat_cols_le = list(set(X_train.columns)- set(num_cols) - set(cat_cols_ohe)) #those that need label encoding


scaler= StandardScaler()

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])


knn_model = KNeighborsClassifier(n_neighbors = 11) 
knn_model.fit(X_train,y_train)
predicted_y = knn_model.predict(X_test)
accuracy_knn = knn_model.score(X_test,y_test)
print("KNN accuracy:",accuracy_knn)


print(classification_report(y_test, predicted_y))


svc_model = SVC(random_state = 1)
svc_model.fit(X_train,y_train)
predict_y = svc_model.predict(X_test)
accuracy_svc = svc_model.score(X_test,y_test)
print("SVM accuracy is :",accuracy_svc)


print(classification_report(y_test, predict_y))


lr_model = LogisticRegression()
lr_model.fit(X_train,y_train)
accuracy_lr = lr_model.score(X_test,y_test)
print("Logistic Regression accuracy is :",accuracy_lr)


lr_pred= lr_model.predict(X_test)
report = classification_report(y_test,lr_pred)
print(report)


y_pred_prob = lr_model.predict_proba(X_test)[:,1]
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)


dt_model = DecisionTreeClassifier()
dt_model.fit(X_train,y_train)
predictdt_y = dt_model.predict(X_test)
accuracy_dt = dt_model.score(X_test,y_test)
print("Decision Tree accuracy is :",accuracy_dt)


print(classification_report(y_test, predictdt_y))


a_model = AdaBoostClassifier()
a_model.fit(X_train,y_train)
a_preds = a_model.predict(X_test)
print("AdaBoost Classifier accuracy")
metrics.accuracy_score(y_test, a_preds)


print(classification_report(y_test, a_preds))


gb = GradientBoostingClassifier()
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
print("Gradient Boosting Classifier", accuracy_score(y_test, gb_pred))


print(classification_report(y_test, gb_pred))


from sklearn.ensemble import VotingClassifier
clf1 = GradientBoostingClassifier(random_state=0)
clf2 = LogisticRegression()
clf3 = AdaBoostClassifier(random_state=0)
eclf1 = VotingClassifier(estimators=[('gbc', clf1), ('lr', clf2), ('abc', clf3)], voting='soft')
eclf1.fit(X_train, y_train)
predictions = eclf1.predict(X_test)
print("Final Accuracy Score ")
print(accuracy_score(y_test, predictions))


print(classification_report(y_test, predictions))


# Added: save the final predictions with their row labels
import sys
pd.DataFrame({"row": X_test.index, "prediction": predictions}).to_csv(sys.argv[1], index=False)
