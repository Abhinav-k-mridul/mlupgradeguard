# BIKE SHARING DEMAND [ RMSLE:: 0.3194], by rajmehra03 on Kaggle, version 10, licence Apache 2.0
# https://www.kaggle.com/code/rajmehra03/bike-sharing-demand-rmsle-0-3194
# SHA-256 of the files this was made from (they are not in Git):
#   bike-sharing-demand-rmsle-0-3194.ipynb
#     e422d09ee8b30c47f9ae3bfbcc46abfd5029169bc545653dc43869c6dbc11fae
#   data/train.csv
#     0cf70c35eeb6405a40cc9e124854e2da901fa88fe7374a75d141e7401bf4c857
#   data/test.csv
#     3f1d0ebb197ba9b9a79280b30912093ce18959fac6e1931691092cda449eb63e
# UNMARKED version: the notebook's code word for word, except for these edits:
#   - file paths, also the one of the submission
#   - random_state=0 in the random forest of the grid search (cell 58), where it was missing
#   - removed: all plots, with the imports of matplotlib, seaborn and missingno
#   - removed by rules 2 and 7: the model SVR from the two lists in cell 52. The submission does not
#     use it, and its score stops in both versions, so this is not caused by the upgrade: some of its
#     predictions are below -1, and the log error cannot be computed for them
#   - removed: the lines that hide warnings (cell 3), so that warnings can be seen
# NOT repaired:
#   - cell 23, df[:].corr() with the text column datetime. It is only used for a plot, but new pandas
#     is expected to stop there (rule 7)
#   - "auto" in max_features (cell 58). Neither version of scikit-learn accepts it, so those fits
#     fail with a warning and the search goes on with sqrt and log2
# Run it from the project folder, with LOKY_MAX_CPU_COUNT=1, so that n_jobs=-1 uses one thread.

# Ignore  the warnings

# data visualisation and manipulation
import numpy as np
import pandas as pd
#configure
# sets matplotlib to inline and displays graphs below the corressponding cell.

#import the necessary modelling algos.

#classifiaction.
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC,SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

#regression
from sklearn.linear_model import LinearRegression,Ridge,Lasso,RidgeCV
from sklearn.ensemble import RandomForestRegressor,BaggingRegressor,GradientBoostingRegressor,AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

#model selection
from sklearn.model_selection import train_test_split,cross_validate
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV

#evaluation metrics
from sklearn.metrics import mean_squared_log_error,mean_squared_error, r2_score,mean_absolute_error # for regression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score  # for classification
 


train=pd.read_csv(r'evaluation/notebooks/bike_sharing_03/data/train.csv')
test=pd.read_csv(r'evaluation/notebooks/bike_sharing_03/data/test.csv')
df=train.copy()
test_df=test.copy()
df.head()


df.columns.unique()


df.info()


df.isnull().sum()  # implies no null values and hence no imputation needed ::).


# let us consider season.
df.season.value_counts()


#holiday
df.holiday.value_counts()


#holiday
df.workingday.value_counts()


#weather
df.weather.value_counts()


# 1-> spring
# 2-> summer
# 3-> fall
# 4-> winter


df.describe()


# just to visualize.


# can also be visulaized using histograms for all the continuous variables.
df.temp.unique()


#corelation matrix.
cor_mat= df[:].corr()
mask = np.array(cor_mat)
mask[np.tril_indices_from(mask)] = False


# # seperating season as per values. this is bcoz this will enhance features.
season=pd.get_dummies(df['season'],prefix='season')
df=pd.concat([df,season],axis=1)
df.head()
season=pd.get_dummies(test_df['season'],prefix='season')
test_df=pd.concat([test_df,season],axis=1)
test_df.head()


# # # same for weather. this is bcoz this will enhance features.
weather=pd.get_dummies(df['weather'],prefix='weather')
df=pd.concat([df,weather],axis=1)
df.head()
weather=pd.get_dummies(test_df['weather'],prefix='weather')
test_df=pd.concat([test_df,weather],axis=1)
test_df.head()


# # # now can drop weather and season.
df.drop(['season','weather'],inplace=True,axis=1)
df.head()
test_df.drop(['season','weather'],inplace=True,axis=1)
test_df.head()

# # # also I dont prefer both registered and casual but for ow just let them both.


df["hour"] = [t.hour for t in pd.DatetimeIndex(df.datetime)]
df["day"] = [t.dayofweek for t in pd.DatetimeIndex(df.datetime)]
df["month"] = [t.month for t in pd.DatetimeIndex(df.datetime)]
df['year'] = [t.year for t in pd.DatetimeIndex(df.datetime)]
df['year'] = df['year'].map({2011:0, 2012:1})
df.head()


test_df["hour"] = [t.hour for t in pd.DatetimeIndex(test_df.datetime)]
test_df["day"] = [t.dayofweek for t in pd.DatetimeIndex(test_df.datetime)]
test_df["month"] = [t.month for t in pd.DatetimeIndex(test_df.datetime)]
test_df['year'] = [t.year for t in pd.DatetimeIndex(test_df.datetime)]
test_df['year'] = test_df['year'].map({2011:0, 2012:1})
test_df.head()


# now can drop datetime column.
df.drop('datetime',axis=1,inplace=True)
df.head()


cor_mat= df[:].corr()
mask = np.array(cor_mat)
mask[np.tril_indices_from(mask)] = False


df.drop(['casual','registered'],axis=1,inplace=True)


df.head()


# with hour.


# note that month affects season and that effects wheteher people take bike or not. like climate conditions rainy,hazy etc... .


# 0 for 2011 and 1 for 2012. Hence demand has increased over the years.


# for temp


new_df=df.copy()
new_df.temp.describe()
new_df['temp_bin']=np.floor(new_df['temp'])//5
new_df['temp_bin'].unique()
# now we can visualize as follows


# and similarly we can do for other continous variables and see how it effect the target variable.


df.head()


df.columns.to_series().groupby(df.dtypes).groups


x_train,x_test,y_train,y_test=train_test_split(df.drop('count',axis=1),df['count'],test_size=0.25,random_state=42)


models=[RandomForestRegressor(),AdaBoostRegressor(),BaggingRegressor(),KNeighborsRegressor()]
model_names=['RandomForestRegressor','AdaBoostRegressor','BaggingRegressor','KNeighborsRegressor']
rmsle=[]
d={}
for model in range (len(models)):
    clf=models[model]
    clf.fit(x_train,y_train)
    test_pred=clf.predict(x_test)
    rmsle.append(np.sqrt(mean_squared_log_error(test_pred,y_test)))
d={'Modelling Algo':model_names,'RMSLE':rmsle}   
d
    


rmsle_frame=pd.DataFrame(d)
rmsle_frame


#for random forest regresion.
no_of_test=[500]
params_dict={'n_estimators':no_of_test,'n_jobs':[-1],'max_features':["auto",'sqrt','log2']}
clf_rf=GridSearchCV(estimator=RandomForestRegressor(random_state=0),param_grid=params_dict,scoring='neg_mean_squared_log_error')
clf_rf.fit(x_train,y_train)
pred=clf_rf.predict(x_test)
print((np.sqrt(mean_squared_log_error(pred,y_test))))


clf_rf.best_params_


# for KNN
n_neighbors=[]
for i in range (0,50,5):
    if(i!=0):
        n_neighbors.append(i)
params_dict={'n_neighbors':n_neighbors,'n_jobs':[-1]}
clf_knn=GridSearchCV(estimator=KNeighborsRegressor(),param_grid=params_dict,scoring='neg_mean_squared_log_error')
clf_knn.fit(x_train,y_train)
pred=clf_knn.predict(x_test)
print((np.sqrt(mean_squared_log_error(pred,y_test))))


clf_knn.best_params_


import sys  # added: the submission is saved to the file named on the command line
pred=clf_rf.predict(test_df.drop('datetime',axis=1))
d={'datetime':test['datetime'],'count':pred}
ans=pd.DataFrame(d)
ans.to_csv(sys.argv[1],index=False) # saving to a csv file for predictions on kaggle.
