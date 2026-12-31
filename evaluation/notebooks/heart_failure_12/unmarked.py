# Heart Failure Prediction | With Ensemble Models, by arezoodahesh on Kaggle, version 8, licence Apache 2.0
# https://www.kaggle.com/code/arezoodahesh/heart-failure-prediction-with-ensemble-models
# SHA-256 of the files this was made from (they are not in Git):
#   heart-failure-prediction-with-ensemble-models.ipynb
#     e9ceb4a73eeb7341fb1e300be54fbc5e484c907828896e7f8961eefba02729bb
#   data/heart.csv
#     948420b084d8a3a0ca42b8419fce9aee175879e43f8aedf712377899a67aa49b
# UNMARKED version: the notebook's code word for word, except for these edits:
#   - file path
#   - removed: all plots, the plotting function preprocess, the styled table in cell 67, and the
#     imports of matplotlib and seaborn
#   - removed: the column search with mlxtend (cells 38 and 39). It is only printed: cell 40 types
#     the chosen columns by hand
#   - removed: warnings.filterwarnings("ignore"), so that warnings can be seen
#   - added at the end: the final predictions are saved to the file named on the command line
# There is no marked version: this notebook stops in old at criterion='mse' in cell 54.
# That line is part of the final model, so it was not repaired.
# Run it from the project folder.

import numpy as np 
import pandas as pd 

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


import numpy as np 
import pandas as pd

# ---------------------------------------------------------
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, f1_score,confusion_matrix, recall_score, precision_score, classification_report
from sklearn.metrics import average_precision_score

# ---------------------------------------------------------
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

# ---------------------------------------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, StackingClassifier, RandomForestClassifier



def outlier_detect(df, col):
    q1_col = Q1[col]
    iqr_col = IQR[col]
    q3_col = Q3[col]
    return df[((df[col] < (q1_col - 1.5 * iqr_col)) |(df[col] > (q3_col + 1.5 * iqr_col)))]

# ---------------------------------------------------------
def outlier_detect_normal(df, col):
    m = df[col].mean()
    s = df[col].std()
    return df[((df[col]-m)/s).abs()>3]

# ---------------------------------------------------------
def lower_outlier(df, col):
    q1_col = Q1[col]
    iqr_col = IQR[col]
    q3_col = Q3[col]
    lower = df[(df[col] < (q1_col - 1.5 * iqr_col))]
    return lower

# ---------------------------------------------------------
def upper_outlier(df, col):
    q1_col = Q1[col]
    iqr_col = IQR[col]
    q3_col = Q3[col]
    upper = df[(df[col] > (q3_col + 1.5 * iqr_col))]
    return upper

# ---------------------------------------------------------
def replace_upper(df, col):
    q1_col = Q1[col]
    iqr_col = IQR[col]
    q3_col = Q3[col]
    tmp = 9999999
    upper = q3_col + 1.5 * iqr_col
    df[col] = df[col].where(lambda x: (x < (upper)), tmp)
    df[col] = df[col].replace(tmp, upper)
    print('outlier replace with upper bound - {}' .format(col)) 
    
# ---------------------------------------------------------
def replace_lower(df, col):
    q1_col = Q1[col]
    iqr_col = IQR[col]
    q3_col = Q3[col]
    tmp = 1111111
    lower = q1_col - 1.5 * iqr_col
    df[col] = df[col].where(lambda x: (x > (lower)), tmp)
    df[col] = df[col].replace(tmp, lower)
    print('outlier replace with lower bound - {}' .format(col)) 

# ---------------------------------------------------------
# ---------------------------------------------------------
def Cls_model_RndSrch_Tune(model, Data, X, y, params):
    
    clf = RandomizedSearchCV(model, params, scoring ='accuracy', cv = 5, n_jobs=-1)
    clf.fit(X, y)
    
    print("best score is :" , clf.best_score_)
    print("best estimator is :" , clf.best_estimator_)
    print("best Params is :" , clf.best_params_)
    
    return (clf.best_score_)

# ---------------------------------------------------------
def Cls_model_GrdSrch_Tune(model, Data, X, y, params):
    
    clf = GridSearchCV(model, params, scoring ='accuracy', cv = 5, n_jobs=-1)
    clf.fit(X, y)
    
    print("best score is :" , clf.best_score_)
    print("best estimator is :" , clf.best_estimator_)
    print("best Params is :" , clf.best_params_)
    
    return (clf.best_score_)


df = pd.read_csv("evaluation/notebooks/heart_failure_12/data/heart.csv")
df.head()


df.shape


df.info()


df.describe().T


df.isnull().sum()


df.loc[:, 'HeartDisease'].value_counts()


categorical_feature = df.dtypes==object
final_categorical_feature = df.columns[categorical_feature].tolist()
# ---------------------------------------------------------
final_numeric_feature = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']


Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)
IQR = Q3 - Q1


for i in range(len(final_numeric_feature)):
    print("IQR => {}: {}".format(final_numeric_feature[i],(outlier_detect(df[final_numeric_feature],final_numeric_feature[i]).shape[0])))
    print("Z_Score => {}: {}".format(final_numeric_feature[i],(outlier_detect_normal(df[final_numeric_feature],final_numeric_feature[i]).shape[0])))
    print("********************************")


outlier = []
for i in range(len(final_numeric_feature)):
    if outlier_detect(df[final_numeric_feature],final_numeric_feature[i]).shape[0] !=0:
        outlier.append(final_numeric_feature[i])

outlier


for i in range(len(outlier)):
    replace_upper(df, outlier[i]) 
    
print("\n********************************\n")
for i in range(len(outlier)):
    replace_lower(df, outlier[i])


for i in range(len(final_numeric_feature)):
    print("IQR => {}: {}".format(final_numeric_feature[i],(outlier_detect(df,final_numeric_feature[i]).shape[0])))
    print("Z_Score => {}: {}".format(final_numeric_feature[i],(outlier_detect_normal(df,final_numeric_feature[i]).shape[0])))
    print("********************************")


df.isnull().sum()


le = LabelEncoder() 
df[final_categorical_feature] = df[final_categorical_feature].apply(lambda col: le.fit_transform(col)) 
df.head(5)


df.loc[df.duplicated()].shape


x = df.drop("HeartDisease", axis = 1)
y = df['HeartDisease']


x_train, x_test, y_train, y_test = train_test_split(x, y, random_state =100 ,stratify=y, test_size = 0.3)
print(y_train.value_counts())


scale = MinMaxScaler()
col = ['Age', 'ChestPainType', 'RestingBP', 'Cholesterol',
       'RestingECG', 'MaxHR', 'Oldpeak', 'ST_Slope']

x_train[col] = scale.fit_transform(x_train[col])
x_test[col] = scale.transform(x_test[col])


x_train_new = x_train[['Sex','Cholesterol','FastingBS','RestingECG','ExerciseAngina','Oldpeak','ST_Slope']]
x_test_new = x_test[['Sex','Cholesterol','FastingBS','RestingECG','ExerciseAngina','Oldpeak','ST_Slope']]


DT = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=0)
DT.fit(x_train_new, y_train)

y_test_pred_DT = DT.predict(x_test_new)
y_train_pred_DT = DT.predict(x_train_new)

test_acc_DT = accuracy_score(y_test, y_test_pred_DT)
train_acc_DT = accuracy_score(y_train, y_train_pred_DT)
scores_DT = cross_val_score(DT, x_train_new , y_train , cv = 10, scoring = 'accuracy' )

precision_score_DT = precision_score(y_test, y_test_pred_DT)
recall_score_DT = recall_score(y_test, y_test_pred_DT)
f1_score_DT = f1_score(y_test, y_test_pred_DT)
conf_DT = confusion_matrix(y_test, y_test_pred_DT)


print("Tain set Accuracy: ", train_acc_DT)
print("Test set Accuracy: ", test_acc_DT)
print("cv:  %s\n"% scores_DT.mean())
print("************************************************")
print("precision_score: ", precision_score_DT)
print("recall_score: ", recall_score_DT)
print("f1_score: ", f1_score_DT)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_DT))


RF = RandomForestClassifier(criterion='entropy', min_samples_leaf=2, n_estimators=25,
                       random_state=0)

RF.fit(x_train_new, y_train)

y_test_pred_RF = RF.predict(x_test_new)
y_train_pred_RF = RF.predict(x_train_new)

test_acc_RF = accuracy_score(y_test, y_test_pred_RF)
train_acc_RF = accuracy_score(y_train, y_train_pred_RF)
scores_RF= cross_val_score(RF, x_train_new , y_train , cv = 10, scoring = 'accuracy' )

precision_score_RF = precision_score(y_test, y_test_pred_RF)
recall_score_RF = recall_score(y_test, y_test_pred_RF)
f1_score_RF = f1_score(y_test, y_test_pred_RF)
conf_RF = confusion_matrix(y_test, y_test_pred_RF)


print("Tain set Accuracy: ", train_acc_RF)
print("Test set Accuracy: ", test_acc_RF)
print("cv:  %s\n"% scores_RF.mean())
print("************************************************")
print("precision_score: ", precision_score_RF)
print("recall_score: ", recall_score_RF)
print("f1_score: ", f1_score_RF)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_RF))


MLP = MLPClassifier(hidden_layer_sizes=10, learning_rate_init=0.1, random_state=0,
              solver='sgd')
MLP.fit(x_train_new, y_train)

y_test_pred_MLP = MLP.predict(x_test_new)
y_train_pred_MLP = MLP.predict(x_train_new)

test_acc_MLP = accuracy_score(y_test, y_test_pred_MLP)
train_acc_MLP = accuracy_score(y_train, y_train_pred_MLP)
scores_MLP = cross_val_score(MLP, x_train_new , y_train , cv = 10, scoring = 'accuracy' )

precision_score_MLP = precision_score(y_test, y_test_pred_MLP)
recall_score_MLP = recall_score(y_test, y_test_pred_MLP)
f1_score_MLP = f1_score(y_test, y_test_pred_MLP)
conf_MLP = confusion_matrix(y_test, y_test_pred_MLP)


print("Tain set Accuracy: ", train_acc_MLP)
print("Test set Accuracy: ", test_acc_MLP)
print("cv:  %s\n"% scores_MLP.mean())
print("************************************************")
print("precision_score: ", precision_score_MLP)
print("recall_score: ", recall_score_MLP)
print("f1_score: ", f1_score_MLP)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_MLP))


SVM = SVC(C=10, gamma=0.5, kernel='poly', random_state=0, probability=True)
SVM.fit(x_train_new, y_train)

y_test_pred_SVM = SVM.predict(x_test_new)
y_train_pred_SVM = SVM.predict(x_train_new)

test_acc_SVM = accuracy_score(y_test, y_test_pred_SVM)
train_acc_SVM = accuracy_score(y_train, y_train_pred_SVM)
scores_SVM = cross_val_score(SVM, x_train_new , y_train , cv = 10, scoring = 'accuracy' )

precision_score_SVM = precision_score(y_test, y_test_pred_SVM, average='macro')
recall_score_SVM = recall_score(y_test, y_test_pred_SVM, average='macro')
f1_score_SVM = f1_score(y_test, y_test_pred_SVM, average='macro')
conf_SVM = confusion_matrix(y_test, y_test_pred_SVM)


print("Tain set Accuracy: ", train_acc_SVM)
print("Test set Accuracy: ", test_acc_SVM)
print("cv:  %s\n"% scores_SVM.mean())
print("************************************************")
print("precision_score: ", precision_score_SVM)
print("recall_score: ", recall_score_SVM)
print("f1_score: ", f1_score_SVM)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_SVM))


ET = ExtraTreesClassifier(max_depth=4, min_samples_leaf=4, min_samples_split=4,
                     n_estimators=200, random_state=0)
ET.fit(x_train_new, y_train)

y_test_pred_ET = ET.predict(x_test_new)
y_train_pred_ET = ET.predict(x_train_new)

test_acc_ET = accuracy_score(y_test, y_test_pred_ET)
train_acc_ET = accuracy_score(y_train, y_train_pred_ET)
scores_ET = cross_val_score(ET, x_train_new , y_train , cv = 10, scoring = 'accuracy' )

precision_score_ET = precision_score(y_test, y_test_pred_ET)
recall_score_ET = recall_score(y_test, y_test_pred_ET)
f1_score_ET = f1_score(y_test, y_test_pred_ET)
conf_ET = confusion_matrix(y_test, y_test_pred_ET)


print("Tain set Accuracy: ", train_acc_ET)
print("Test set Accuracy: ", test_acc_ET)
print("cv:  %s\n"% scores_ET.mean())
print("************************************************")
print("precision_score: ", precision_score_ET)
print("recall_score: ", recall_score_ET)
print("f1_score: ", f1_score_ET)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_ET))


GB = GradientBoostingClassifier(criterion='mse', loss='exponential',
                           min_samples_leaf=4, min_samples_split=6,
                           n_estimators=25, random_state=0)
GB.fit(x_train_new, y_train)

y_test_pred_GB = GB.predict(x_test_new)
y_train_pred_GB = GB.predict(x_train_new)

test_acc_GB = accuracy_score(y_test, y_test_pred_GB)
train_acc_GB = accuracy_score(y_train, y_train_pred_GB)
scores_GB = cross_val_score(GB, x_train_new , y_train , cv = 10, scoring = 'accuracy' )


precision_score_GB = precision_score(y_test, y_test_pred_GB)
recall_score_GB = recall_score(y_test, y_test_pred_GB)
f1_score_GB = f1_score(y_test, y_test_pred_GB)
conf_GB = confusion_matrix(y_test, y_test_pred_GB)

print("Tain set Accuracy: ", train_acc_GB)
print("Test set Accuracy: ", test_acc_GB)
print("cv:  %s\n"% scores_GB.mean())
print("************************************************")
print("precision_score: ", precision_score_GB)
print("recall_score: ", recall_score_GB)
print("f1_score: ", f1_score_GB)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_GB))


LR = LogisticRegression(C=2, penalty='l1', random_state=0, solver='liblinear')
LR.fit(x_train_new, y_train)

y_test_pred_LR = LR.predict(x_test_new)
y_train_pred_LR = LR.predict(x_train_new)

test_acc_LR = accuracy_score(y_test, y_test_pred_LR)
train_acc_LR = accuracy_score(y_train, y_train_pred_LR)
scores_LR = cross_val_score(LR, x_train_new , y_train , cv = 10, scoring = 'accuracy' )

precision_score_LR = precision_score(y_test, y_test_pred_LR)
recall_score_LR = recall_score(y_test, y_test_pred_LR)
f1_score_LR = f1_score(y_test, y_test_pred_LR)
conf_LR = confusion_matrix(y_test, y_test_pred_LR)


print("Tain set Accuracy: ", train_acc_LR)
print("Test set Accuracy: ", test_acc_LR)
print("cv:  %s\n"% scores_LR.mean())
print("************************************************")
print("precision_score: ", precision_score_LR)
print("recall_score: ", recall_score_LR)
print("f1_score: ", f1_score_LR)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_LR))


k_range = list(range(2,25))
scores = []

for k in k_range:
    KNN = KNeighborsClassifier(n_neighbors=k)
    KNN.fit(x_train_new, y_train)
    y_pred = KNN.predict(x_test_new)
    scores.append(accuracy_score(y_test, y_pred))


d = {'best features number': range(2,25), 'train_score': scores}
df = pd.DataFrame(data=d)
print("max accuracy:",df["train_score"].max())
print("max accuracy id:",df["train_score"].idxmax())


KNN = KNeighborsClassifier(n_neighbors=8)
KNN.fit(x_train_new, y_train)

y_test_pred_KNN = KNN.predict(x_test_new)
y_train_pred_KNN = KNN.predict(x_train_new)

test_acc_KNN = accuracy_score(y_test, y_test_pred_KNN)
train_acc_KNN = accuracy_score(y_train, y_train_pred_KNN)
scores_KNN = cross_val_score(KNN, x_train_new , y_train , cv = 10, scoring = 'accuracy' )

precision_score_KNN = precision_score(y_test, y_test_pred_KNN)
recall_score_KNN = recall_score(y_test, y_test_pred_KNN)
f1_score_KNN = f1_score(y_test, y_test_pred_KNN)
conf_KNN = confusion_matrix(y_test, y_test_pred_KNN)

print("Tain set Accuracy: ", train_acc_KNN)
print("Test set Accuracy: ", test_acc_KNN)
print("cv:  %s\n"% scores_KNN.mean())
print("************************************************")
print("precision_score: ", precision_score_KNN)
print("recall_score: ", recall_score_KNN)
print("f1_score: ", f1_score_KNN)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_KNN))


estimators = [('DT', DT),
              ('RF', RF),
              ('SVM', SVM),
              ('MLP', MLP),
              ('ET', ET),
              ('LR', LR),
              ('KNN', KNN),
              ('GB', GB),
             ]

SC_tune_LR = StackingClassifier(estimators = estimators, final_estimator = LR)
SC_tune_LR.fit(x_train_new, y_train)

y_test_pred_SC_tune_LR = SC_tune_LR.predict(x_test_new)
y_train_pred_SC_tune_LR = SC_tune_LR.predict(x_train_new)

test_acc_SC_tune_LR = accuracy_score(y_test, y_test_pred_SC_tune_LR)
train_acc_SC_tune_LR = accuracy_score(y_train, y_train_pred_SC_tune_LR)
scores_SC_tune_LR = cross_val_score(SC_tune_LR, x_train_new , y_train , cv = 10, scoring = 'accuracy' )


precision_score_SC_tune_LR = precision_score(y_test, y_test_pred_SC_tune_LR)
recall_score_SC_tune_LR = recall_score(y_test, y_test_pred_SC_tune_LR)
f1_score_SC_tune_LR = f1_score(y_test, y_test_pred_SC_tune_LR)
conf_SC_tune_LR = confusion_matrix(y_test, y_test_pred_SC_tune_LR)

print("Tain set Accuracy: ", train_acc_SC_tune_LR)
print("Test set Accuracy: ", test_acc_SC_tune_LR)
print("cv:  %s\n"% scores_SC_tune_LR.mean())
print("************************************************")
print("precision_score: ", precision_score_SC_tune_LR)
print("recall_score: ", recall_score_SC_tune_LR)
print("f1_score: ", f1_score_SC_tune_LR)
print("************************************************")
print("\nReport:\n%s\n"%classification_report(y_test, y_test_pred_SC_tune_LR))


models = []
models.append(('DT', DT))
models.append(('RF', RF))
models.append(('MLP', MLP))
models.append(('SVM', SVM))
models.append(('ET', ET))
models.append(('LR', LR))
models.append(('KNN', KNN))
models.append(('GB', GB))
models.append(('SC', SC_tune_LR))

results = []
names = []
for name, model in models:
    kfold = KFold(n_splits=10, random_state=100, shuffle=True)
    cv_results = cross_val_score(model, x_train_new, y_train, cv=kfold, scoring='accuracy')
    results.append(cv_results)
    names.append(name)
    score = "%s: %f (%f)" % (name, cv_results.mean(), cv_results.std())
    print(score)


compare_models = [('Decision Tree', train_acc_DT, test_acc_DT, scores_DT.mean(), precision_score_DT, recall_score_DT, f1_score_DT, ''),
          ('Random Forest', train_acc_RF, test_acc_RF, scores_RF.mean(), precision_score_RF, recall_score_RF, f1_score_RF, 'The first best'),
          ('Neural Network', train_acc_MLP, test_acc_MLP, scores_MLP.mean(), precision_score_MLP, recall_score_MLP, f1_score_MLP,''),
          ('SVC', train_acc_SVM, test_acc_SVM, scores_SVM.mean(), precision_score_SVM, recall_score_SVM, f1_score_SVM,''),
          ('Extra Tree', train_acc_ET, test_acc_ET, scores_ET.mean(), precision_score_ET, recall_score_ET, f1_score_ET,''),
          ('GradientBoosting', train_acc_GB, test_acc_GB, scores_GB.mean(), precision_score_GB, recall_score_GB, f1_score_GB,''),
          ('Logistic Regression', train_acc_LR, test_acc_LR, scores_LR.mean(), precision_score_LR, recall_score_LR, f1_score_LR,''),
          ('KNN', train_acc_KNN, test_acc_KNN, scores_KNN.mean(), precision_score_KNN, recall_score_KNN, f1_score_KNN,''),
          ('Stacking', train_acc_SC_tune_LR, test_acc_SC_tune_LR, scores_SC_tune_LR.mean(), precision_score_SC_tune_LR, recall_score_SC_tune_LR, f1_score_SC_tune_LR,'The second best'),
         ]


predict = pd.DataFrame(data = compare_models, columns=['Model', 'Train_accuracy', 'Test_accuracy', 'CV_score','precision_score', 'recall_score', 'f1_score', 'Description'])


conf_matrix_RF = confusion_matrix(y_test, y_test_pred_RF)


conf_matrix_SC = confusion_matrix(y_test, y_test_pred_SC_tune_LR)


y_pred_cross_val_RF = cross_val_predict(RF, x_test_new, y_test, cv=10)
conf_matrix_cross_val_RF = confusion_matrix(y_test, y_pred_cross_val_RF)


y_pred_cross_val_SC = cross_val_predict(SC_tune_LR, x_test_new, y_test, cv=10)
conf_matrix_cross_val_SC = confusion_matrix(y_test, y_pred_cross_val_SC)


# Added: save the final predictions with their row labels. SC_tune_LR is the last model evaluated
import sys
pd.DataFrame({"row": x_test.index, "prediction": y_test_pred_SC_tune_LR}).to_csv(sys.argv[1], index=False)
