# Heart Disease, by aromadsouza on Kaggle, version 12, licence Apache 2.0
# https://www.kaggle.com/code/aromadsouza/heart-disease
# UNMARKED version: the notebook's code word for word, except for these edits:
#   - file path
#   - random_state=0 in the train/test split (cell 11), the last tree (cell 81) and the last
#     search (cell 82), where it was missing. The notebook sets no seed anywhere
#   - removed: the plots (cells 25, 35 and 42), with mlxtend, seaborn and plot_confusion_matrix
#   - removed: the resampling cells (36 to 41), an unused model that needs imbalanced-learn
#   - added at the end: the final predictions are saved to the file named on the command line
# Run it from the project folder.

# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session


data=pd.read_csv('evaluation/notebooks/heart_failure_07/data/heart.csv')
data


data.dtypes


data.isnull().sum()


x =data.iloc[:,0:11]
x


y=data['HeartDisease']
y


data.Age.unique()


data.iloc[:,11].unique()


nomi_col=[2,6,10]
ordi_col=[1,8]
num_col=[0,3,4,5,7,9]


from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler
from sklearn.compose import make_column_transformer
from sklearn import set_config
trans = make_column_transformer((OneHotEncoder(sparse=False),nomi_col),
                               (OrdinalEncoder(),ordi_col),
                               (StandardScaler(),num_col),
                                remainder='passthrough')
set_config(display='diagram')
trans


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size= 0.2, random_state=0)


from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
Model= KNeighborsClassifier(10)
pipe = make_pipeline(trans, Model)


Model


pipe


pipe.fit(x_train, y_train)


pred=pipe.predict (x_test)


pred


from sklearn.metrics import accuracy_score
accuracy_score(pred, y_test)*100


from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
perceptronalg= KNeighborsClassifier(10)
pipe = make_pipeline(trans, perceptronalg)


from sklearn.linear_model import Perceptron
from sklearn.pipeline import make_pipeline
prc = Perceptron(class_weight='balanced')
#perceptronalg= KNeighborsClassifier(2)
pipe_prc = make_pipeline(trans,prc)
pipe_prc


pipe_prc.fit(x_train,y_train)


pred_prc= pipe_prc.predict(x_test)


accuracy_score(pred_prc, y_test)*100


x2=data.loc[:,['MaxHR','Age']]
y2=data.HeartDisease
#Model= KNeighborsClassifier(10)
prc = Perceptron(class_weight='balanced')

prc.fit(x2,y2)


from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
model= LogisticRegression (solver='liblinear')
pipe= make_pipeline(trans,model)
pipe


pipe.fit(x_train,y_train)


prediction = pipe.predict(x_test)


prediction


accuracy_score(prediction,y_test)*100


from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
algorithm=SVC()
pipe3= make_pipeline(trans,algorithm)
pipe3


pipe3.fit(x_train,y_train)


prediction3=pipe3.predict(x_test)


accuracy_score(prediction3,y_test)*100


from sklearn.metrics import accuracy_score
accuracy_score(pred, y_test)*100


from sklearn.ensemble import VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression


model2 = KNeighborsClassifier(5)
model3 = SVC()
model4 = LogisticRegression(solver= 'liblinear')
voting = VotingClassifier(estimators = [('x1',model2), ('x2',model3),('x3',model4)],voting = 'hard',verbose=True)
from sklearn.pipeline import make_pipeline
voting_pipe = make_pipeline(trans, voting)


voting_pipe


voting_pipe.fit(x_train, y_train)


voting_prediction = voting_pipe.predict(x_test)
voting_prediction


accuracy_score(voting_prediction, y_test)*100


from sklearn.ensemble import BaggingClassifier
from sklearn.svm import SVC
model15 = SVC()
model16 = BaggingClassifier(base_estimator = SVC())


from sklearn.pipeline import make_pipeline
pipe5 = make_pipeline(trans, model16)
pipe5


pipe5.fit(x_train,y_train)


prediction5 = pipe5.predict(x_test)
prediction5


accuracy_score(prediction5, y_test)*100


from sklearn.tree import DecisionTreeClassifier
model17 = DecisionTreeClassifier()
pipe6 = make_pipeline(trans,model17)
pipe6


pipe6.fit(x_train,y_train)


prediction6 = pipe6.predict(x_test)
prediction6


accuracy_score(prediction6,y_test)*100


from sklearn.ensemble import RandomForestClassifier
model18 = RandomForestClassifier(n_estimators=300)
pipe7 = make_pipeline(trans, model18)
pipe7


pipe7.fit(x_train,y_train)


prediction7 = pipe7.predict(x_test)
prediction7


accuracy_score(prediction7,y_test)*100


from sklearn.tree import DecisionTreeClassifier
model19 = DecisionTreeClassifier()
from sklearn.pipeline import make_pipeline
pipe8 = make_pipeline(trans,model19)


from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
params = {'criterion':['gini','entropy'],
         'max_depth':[None,2,6,7,12],
         'min_samples_split':[2,4,7,10],
         'min_samples_leaf':[15,100]}
pipe9 = make_pipeline(trans,GridSearchCV(model19,params,cv=3,n_jobs=-1,verbose=3))
pipe9


pipe9.fit(x_train,y_train)


prediction8 = pipe9.predict(x_test)
prediction8


accuracy_score(prediction8, y_test)*100


pipe9.named_steps


pipe9.named_steps['gridsearchcv'].best_params_


from sklearn.tree import DecisionTreeClassifier
model20 = DecisionTreeClassifier()
from sklearn.pipeline import make_pipeline
pipe10 = make_pipeline(trans,model20)


from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
params = {'criterion':['gini','entropy'],
         'max_depth':[None],
         'min_samples_split':[2],
         'min_samples_leaf':[15]}
pipe10 = make_pipeline(trans,GridSearchCV(model20,params,cv=3,n_jobs=-1,verbose=3))
pipe10


pipe10.fit(x_train,y_train)


prediction11 = pipe10.predict(x_test)


accuracy_score(prediction11,y_test)*100


from sklearn.tree import DecisionTreeClassifier
model21 = DecisionTreeClassifier()
from sklearn.pipeline import make_pipeline
pipe11 = make_pipeline(trans,model21)


from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
params1 = {'criterion':['gini','entropy'],
         'max_depth':[None,2,10,15,20,25,3,5,7,12],
         'min_samples_split':[2,12,16,19,20,5,10,11,13,15,17],
         'min_samples_leaf':[15,20,25,30,35,36,38,40]}
pipe11 = make_pipeline(trans,RandomizedSearchCV(model21,params1,cv=3,n_jobs=-1,verbose=3))
pipe11


pipe11.fit(x_train,y_train)


prediction12= pipe11.predict(x_test)
prediction12


accuracy_score(prediction12,y_test)*100


pipe11.named_steps['randomizedsearchcv'].best_params_


from sklearn.tree import DecisionTreeClassifier
model22 = DecisionTreeClassifier(random_state=0)
from sklearn.pipeline import make_pipeline
pipe12 = make_pipeline(trans,model22)


from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
params1 = {'criterion':['entropy'],
         'max_depth':[5],
         'min_samples_split':[20],
         'min_samples_leaf':[30]}
pipe12 = make_pipeline(trans,RandomizedSearchCV(model22,params1,cv=3,n_jobs=-1,verbose=3,random_state=0))
pipe12


pipe12.fit(x_train,y_train)


prediction13= pipe12.predict(x_test)
prediction13


accuracy_score(prediction13,y_test)*100


# Added: save the final predictions with their row labels. prediction13 is the last model evaluated
import sys
pd.DataFrame({"row": x_test.index, "prediction": prediction13}).to_csv(sys.argv[1], index=False)
