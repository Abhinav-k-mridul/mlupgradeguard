# Heart disease EDA with ML, by mohamedwasef on Kaggle, version 2, licence Apache 2.0
# https://www.kaggle.com/code/mohamedwasef/heart-disease-eda-with-ml
# SHA-256 of the files this was made from (they are not in Git):
#   heart-disease-eda-with-ml.ipynb
#     f1c522199fc274e29d144290df158f27cb7bdb4176d6a70196dcac71db221dde
#   data/heart.csv
#     948420b084d8a3a0ca42b8419fce9aee175879e43f8aedf712377899a67aa49b
# UNMARKED version: the notebook's code word for word, except for these edits:
#   - file path
#   - random_state=0 in the train/test split (cell 119) and the decision tree (cell 137), where it
#     was missing. The notebook sets no seed anywhere
#   - removed: all plots and the imports of matplotlib, seaborn and plotly, with the plot style that
#     cell 9 loads from the internet
#   - removed: only the colouring, .style.background_gradient(cmap='Reds'), of 8 tables (cells 17, 40,
#     52, 80, 89, 96, 102 and 141). It needs jinja2, which our environments do not have. The tables
#     themselves are kept
#   - removed: warnings.filterwarnings('ignore'), so that warnings can be seen
#   - added at the end: the final predictions are saved to the file named on the command line
# Run it from the project folder.

import pandas as pd
import numpy as np


heart_data = pd.read_csv(r'evaluation/notebooks/heart_failure_17/data/heart.csv')


heart_data.head()#show the first 5 rows


heart_data.tail()#show the last 5 rows


heart_data.shape


heart_data.describe()


heart_data.describe(include='O')


heart_data.info()


heart_data.columns


heart_data.nunique()


heart_data.HeartDisease.value_counts()


heart_data.groupby(['Sex','HeartDisease'])['HeartDisease'].count()


heart_data[heart_data['HeartDisease']==1]['ChestPainType'].value_counts()


heart_data.pivot_table(index='Sex',columns='RestingECG',values='HeartDisease',aggfunc='mean')


heart_data.groupby(['ExerciseAngina','HeartDisease'])['HeartDisease'].count()


heart_data[heart_data['HeartDisease']==1]['ST_Slope'].value_counts()


heart_data.pivot_table(index='HeartDisease',columns='Sex',values='Cholesterol',aggfunc='mean')


heart_data.groupby(['FastingBS','HeartDisease'])['HeartDisease'].count()


heart_data.isna().sum()


heart_data.drop_duplicates(inplace=True)


heart_data.shape


heart_data["age_cat"]=pd.cut(heart_data["Age"],4)
heart_data.head(2)


heart_data[["age_cat","HeartDisease"]].groupby("age_cat",as_index=False).mean().sort_values(by="HeartDisease",ascending=False)


heart_data.loc[ heart_data['RestingBP'] <= 120, 'RestingBP'] = 0 #normal (0)
heart_data.loc[(heart_data['RestingBP'] > 120), 'RestingBP'] = 1 #abnormal (1)


heart_data["Cholesterol_cat"]=pd.cut(heart_data["Cholesterol"],3)
heart_data.head()


heart_data[["Cholesterol_cat","HeartDisease"]].groupby("Cholesterol_cat",as_index=False).mean().sort_values(by="HeartDisease",ascending=False)


heart_data["Cholesterol_cat"].value_counts()


heart_data["MaxHR_cat"]=pd.cut(heart_data["MaxHR"],3)


heart_data[["MaxHR_cat","HeartDisease"]].groupby("MaxHR_cat",as_index=False).mean().sort_values(by="HeartDisease",ascending=False)


heart_data["Oldpeak_cat"]=pd.cut(heart_data["Oldpeak"],2)


heart_data[["Oldpeak_cat","HeartDisease"]].groupby("Oldpeak_cat",as_index=False).mean().sort_values(by="HeartDisease",ascending=False)


heart_data.drop(['age_cat','Cholesterol_cat','MaxHR_cat','Oldpeak_cat'],axis=1,inplace=True)


heart_data.head(2)


to_categorical=['Sex','ChestPainType','RestingECG','ExerciseAngina','ST_Slope']

from sklearn.preprocessing import LabelEncoder

L_encoder=LabelEncoder()

for label in to_categorical:
    heart_data[label]=L_encoder.fit_transform(heart_data[label])


heart_data["Age"]=pd.cut(heart_data["Age"],4,labels=[1,2,3,4])
heart_data["Cholesterol"]=pd.cut(heart_data["Cholesterol"],3,labels=[1,2,3])
heart_data["MaxHR"]=pd.cut(heart_data["MaxHR"],3,labels=[1,2,3])
heart_data["Oldpeak"]=pd.cut(heart_data["Oldpeak"],2,labels=[1,2])


heart_data['Age']=heart_data['Age'].astype(int)
heart_data['Cholesterol']=heart_data['Cholesterol'].astype(int)
heart_data['MaxHR']=heart_data['MaxHR'].astype(int)
heart_data['Oldpeak']=heart_data['Oldpeak'].astype(int)


heart_data.head(2)


correlation=heart_data.corr()


max_6_corr=correlation.nlargest(6,"HeartDisease")


#Note : features in y axis corelated to all features in x axis


X=heart_data.drop('HeartDisease',axis=1)
y=heart_data['HeartDisease']
X.shape,y.shape


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_tets=train_test_split(X,y,shuffle=True,test_size=0.3, random_state=0)


print("x train dimensions :",x_train.shape)
print("x test dimensions: ",x_test.shape)
print("y train dimensions :",y_train.shape)
print("y test dimensions :",y_tets.shape)


from sklearn.linear_model import LogisticRegression

LR = LogisticRegression()

LR.fit(x_train,y_train)

print("LR training score :",LR.score(x_train,y_train))
print("LR testing score :",LR.score(x_test,y_tets))

LR_test_score =  round(LR.score(x_test, y_tets) * 100, 2)


LR_predict=LR.predict(x_test)


from sklearn.svm import SVC

svc = SVC()

svc.fit(x_train,y_train)

print("svc training score :",svc.score(x_train,y_train))
print("svc testing score :",svc.score(x_test,y_tets))

svc_test_score =  round(svc.score(x_test, y_tets) * 100, 2)


svc_predict=svc.predict(x_test)


from sklearn.ensemble import RandomForestClassifier

RF = RandomForestClassifier()

RF.fit(x_train,y_train)

print("RF training score :",RF.score(x_train,y_train))
print("RF testing score :",RF.score(x_test,y_tets))

RF_test_score = round(RF.score(x_test, y_tets) * 100, 2)


RF_predict=RF.predict(x_test)


from sklearn.ensemble import GradientBoostingClassifier

GBC = GradientBoostingClassifier()

GBC.fit(x_train,y_train)

print("GBC training score :",GBC.score(x_train,y_train))
print("GBC testing score :",GBC.score(x_test,y_tets))

GBC_test_score = round(GBC.score(x_test, y_tets) * 100, 2)


GBC_predict=GBC.predict(x_test)


from sklearn.neighbors import KNeighborsClassifier

KNN = KNeighborsClassifier()

KNN.fit(x_train,y_train)

print("KNN training score :",KNN.score(x_train,y_train))
print("KNN testing score :",KNN.score(x_test,y_tets))

KNN_test_score = round(KNN.score(x_test, y_tets) * 100, 2)


KNN_predict=KNN.predict(x_test)


from sklearn.tree import DecisionTreeClassifier

DT = DecisionTreeClassifier(random_state=0)

DT.fit(x_train,y_train)

print("DT training score :",DT.score(x_train,y_train))
print("DT testing score :",DT.score(x_test,y_tets))

DT_test_score = round(DT.score(x_test, y_tets) * 100, 2)


DT_predict=DT.predict(x_test)


models = pd.DataFrame({
    'Model': ['Support Vector Machines', 'KNN', 'Logistic Regression', 
              'Random Forest','GradientBoostingClassifier','Decision Tree'
              ],
    'Score': [svc_test_score, KNN_test_score, LR_test_score, 
              RF_test_score, GBC_test_score,DT_test_score 
              ]})
models.sort_values(by='Score', ascending=False)


from sklearn.metrics import confusion_matrix

models_predictions=[LR_predict,svc_predict,RF_predict,GBC_predict,KNN_predict,DT_predict]
label={1:'LR_predict',2:'svc_predict',3:'RF_predict',4:'GBC_predict',5:'KNN_predict',6:'DT_predict'}
for n,model in enumerate(models_predictions,1) :
    cm = confusion_matrix(y_tets,model)


# Added: save the final predictions with their row labels. DT is the last model evaluated
import sys
pd.DataFrame({"row": x_test.index, "prediction": DT_predict}).to_csv(sys.argv[1], index=False)
