# GridSearchCV + KFold CV: The Right Way, by marcinrutecki on Kaggle, version 3, licence Apache 2.0
# https://www.kaggle.com/code/marcinrutecki/gridsearchcv-kfold-cv-the-right-way
# SHA-256 of the files this was made from (they are not in Git):
#   gridsearchcv-kfold-cv-the-right-way.ipynb
#     6835749565d7f939c9b219dd146159eb2ed729ec9f7a5df37473e7ac58437c9e
#   data/heart.csv
#     948420b084d8a3a0ca42b8419fce9aee175879e43f8aedf712377899a67aa49b
# UNMARKED version: the notebook's code word for word, except for these edits:
#   - file path
#   - removed: all plots (cells 3, 24, 28 and 76, and the ROC curve in cell 73), and the imports
#     of matplotlib, seaborn and plotly
#   - added at the end: the final predictions are saved to the file named on the command line
# The notebook sets no n_jobs, so it uses one process. Nothing was changed or limited there.
# Run it from the project folder.

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from collections import Counter


try:
    raw_df = pd.read_csv('evaluation/notebooks/heart_failure_13/data/heart.csv')
except:
    raw_df = pd.read_csv('heart.csv')


raw_df.head()


numerical_columns = list(raw_df.loc[:,['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']])
categorical_columns = list(raw_df.loc[:,['Sex', 'ChestPainType', 'FastingBS', 'RestingECG', 'ExerciseAngina', 'ST_Slope']])


def IQR_method (df,n,features):
    """
    Takes a dataframe and returns an index list corresponding to the observations 
    containing more than n outliers according to the Tukey IQR method.
    """
    outlier_list = []
    
    for column in features:
        # 1st quartile (25%)
        Q1 = np.percentile(df[column], 25)
        # 3rd quartile (75%)
        Q3 = np.percentile(df[column],75)
        # Interquartile range (IQR)
        IQR = Q3 - Q1
        # outlier step
        outlier_step = 1.5 * IQR
        # Determining a list of indices of outliers
        outlier_list_column = df[(df[column] < Q1 - outlier_step) | (df[column] > Q3 + outlier_step )].index
        # appending the list of outliers 
        outlier_list.extend(outlier_list_column)
        
    # selecting observations containing more than x outliers
    outlier_list = Counter(outlier_list)        
    multiple_outliers = list( k for k, v in outlier_list.items() if v > n )
    
    # Calculate the number of records below and above lower and above bound value respectively
    out1 = df[df[column] < Q1 - outlier_step]
    out2 = df[df[column] > Q3 + outlier_step]
    
    print('Total number of deleted outliers is:', out1.shape[0]+out2.shape[0])
    
    return multiple_outliers


# detecting outliers
Outliers_IQR = IQR_method(raw_df,1,numerical_columns)

# dropping outliers
df = raw_df.drop(Outliers_IQR, axis = 0).reset_index(drop=True)


df = pd.get_dummies(df, drop_first=True)


X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size = 0.3, random_state = 42)


from sklearn.preprocessing import StandardScaler

# Creating function for scaling
def Standard_Scaler (df, col_names):
    features = df[col_names]
    scaler = StandardScaler().fit(features.values)
    features = scaler.transform(features.values)
    df[col_names] = features
    
    return df


col_names = numerical_columns
X_train = Standard_Scaler (X_train, col_names)
X_test = Standard_Scaler (X_test, col_names)


from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestClassifier

#We are going to ensure that we have the same splits of the data every time. 
#We can ensure this by creating a KFold object, kf, and passing cv=kf instead of the more common cv=5.

kf = KFold(n_splits=5, shuffle=False)


rf = RandomForestClassifier(n_estimators=50, random_state=13)
rf.fit(X_train, y_train)


y_pred = rf.predict(X_test)


from sklearn.metrics import confusion_matrix, recall_score, precision_score, f1_score, accuracy_score
cm = confusion_matrix(y_test, y_pred)

rf_Recall = recall_score(y_test, y_pred)
rf_Precision = precision_score(y_test, y_pred)
rf_f1 = f1_score(y_test, y_pred)
rf_accuracy = accuracy_score(y_test, y_pred)

print(cm)


from statistics import stdev
score = cross_val_score(rf, X_train, y_train, cv=kf, scoring='recall')
rf_cv_score = score.mean()
rf_cv_stdev = stdev(score)
print('Cross Validation Recall scores are: {}'.format(score))
print('Average Cross Validation Recall score: ', rf_cv_score)
print('Cross Validation Recall standard deviation: ', rf_cv_stdev)


ndf = [(rf_Recall, rf_Precision, rf_f1, rf_accuracy, rf_cv_score, rf_cv_stdev)]

rf_score = pd.DataFrame(data = ndf, columns=
                        ['Recall','Precision','F1 Score', 'Accuracy', 'Avg CV Recall', 'Standard Deviation of CV Recall'])
rf_score.insert(0, 'Random Forest', 'Before tuning hyperparameters')
rf_score


from sklearn.model_selection import GridSearchCV

params = {
    'n_estimators': [130,150,170,190,200],
    'max_depth': [8,10,12,14],
    'min_samples_split': [3,4,5,6],
    'min_samples_leaf': [1,2,3],
    'random_state': [13]
}

grid_rf = GridSearchCV(rf, param_grid=params, cv=kf, 
                          scoring='recall').fit(X_train, y_train)


print('Best parameters:', grid_rf.best_params_)
print('Best score:', grid_rf.best_score_)


y_pred = grid_rf.predict(X_test)


cm = confusion_matrix(y_test, y_pred)

grid_rf_Recall = recall_score(y_test, y_pred)
grid_rf_Precision = precision_score(y_test, y_pred)
grid_rf_f1 = f1_score(y_test, y_pred)
grid_rf_accuracy = accuracy_score(y_test, y_pred)

print(cm)


score2 = cross_val_score(grid_rf, X_train, y_train, cv=kf, scoring='recall')


grid_cv_score = score2.mean()
grid_cv_stdev = stdev(score2)

print('Cross Validation Recall scores are: {}'.format(score2))
print('Average Cross Validation Recall score: ', grid_cv_score)
print('Cross Validation Recall standard deviation: ', grid_cv_stdev)


ndf2 = [(grid_rf_Recall, grid_rf_Precision, grid_rf_f1, grid_rf_accuracy, grid_cv_score, grid_cv_stdev)]

grid_score = pd.DataFrame(data = ndf2, columns=
                        ['Recall','Precision','F1 Score', 'Accuracy', 'Avg CV Recall', 'Standard Deviation of CV Recall'])
grid_score.insert(0, 'Random Forest', 'After tuning hyperparameters')
grid_score


predictions = pd.concat([rf_score, grid_score], ignore_index=True, sort=False)
predictions.sort_values(by=['Avg CV Recall'], ascending=False)


from sklearn.metrics import roc_auc_score
ROCAUCscore = roc_auc_score(y_test, y_pred)
print(f"AUC-ROC Curve for Random Forest with tuned hyperparameters: {ROCAUCscore:.4f}")


y_proba = grid_rf.predict_proba(X_test)


# Added: save the final predictions with their row labels. grid_rf is the last model evaluated
import sys
pd.DataFrame({"row": X_test.index, "prediction": y_pred}).to_csv(sys.argv[1], index=False)
