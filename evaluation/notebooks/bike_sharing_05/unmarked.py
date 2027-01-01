# [ch6] Baseline, by werooring on Kaggle, version 11, licence Apache 2.0
# https://www.kaggle.com/code/werooring/ch6-baseline
# SHA-256 of the files this was made from (they are not in Git):
#   ch6-baseline.ipynb
#     e3650f1794c4253eb677cbaa575c14b8720c3ce5b71665f4bb3ea05feae043c0
#   data/train.csv
#     0cf70c35eeb6405a40cc9e124854e2da901fa88fe7374a75d141e7401bf4c857
#   data/test.csv
#     3f1d0ebb197ba9b9a79280b30912093ce18959fac6e1931691092cda449eb63e
#   data/sampleSubmission.csv
#     58c27951183b10437d6752cf5bac708ae9f80490d991c24ff76de296f71cb2f2
# UNMARKED version: the notebook's code word for word, except for these edits:
#   - file paths, also the one of the submission
# Nothing was removed. The notebook has no plots and uses no random numbers, so no seed was needed.
# Run it from the project folder.

import pandas as pd
# 데이터 경로
data_path = 'evaluation/notebooks/bike_sharing_05/data/'

train = pd.read_csv(data_path + 'train.csv')
test = pd.read_csv(data_path + 'test.csv')
submission = pd.read_csv(data_path + 'sampleSubmission.csv')


# 훈련 데이터에서 weather가 4가 아닌 데이터만 추출
train = train[train['weather'] != 4]


all_data_temp = pd.concat([train, test])
all_data_temp


all_data = pd.concat([train, test], ignore_index=True)
all_data


from datetime import datetime

# 날짜 피처 생성
all_data['date'] = all_data['datetime'].apply(lambda x: x.split()[0])
# 연도 피처 생성
all_data['year'] = all_data['datetime'].apply(lambda x: x.split()[0].split('-')[0])
# 월 피처 생성
all_data['month'] = all_data['datetime'].apply(lambda x: x.split()[0].split('-')[1])
# 시 피처 생성
all_data['hour'] = all_data['datetime'].apply(lambda x: x.split()[1].split(':')[0])
# 요일 피처 생성
all_data["weekday"] = all_data['date'].apply(lambda dateString : datetime.strptime(dateString,"%Y-%m-%d").weekday())


drop_features = ['casual', 'registered', 'datetime', 'date', 'month', 'windspeed']

all_data = all_data.drop(drop_features, axis=1)


# 훈련 데이터와 테스트 데이터 나누기
X_train = all_data[~pd.isnull(all_data['count'])]
X_test = all_data[pd.isnull(all_data['count'])]

# 타깃값 count 제거
X_train = X_train.drop(['count'], axis=1)
X_test = X_test.drop(['count'], axis=1)

y = train['count'] # 타깃값


X_train.head()


import numpy as np

def rmsle(y_true, y_pred, convertExp=True):
    # 지수변환
    if convertExp:
        y_true = np.exp(y_true)
        y_pred = np.exp(y_pred)
        
    # 로그변환 후 결측값을 0으로 변환
    log_true = np.nan_to_num(np.log(y_true+1))
    log_pred = np.nan_to_num(np.log(y_pred+1))
    
    # RMSLE 계산
    output = np.sqrt(np.mean((log_true - log_pred)**2))
    return output


from sklearn.linear_model import LinearRegression

linear_reg_model = LinearRegression()


log_y = np.log(y)  # 타깃값 로그변환
linear_reg_model.fit(X_train, log_y) # 모델 훈련


preds = linear_reg_model.predict(X_train)


print (f'선형회귀의 RMSLE 값 : {rmsle(log_y, preds, True):.4f}')


import sys  # added: the submission is saved to the file named on the command line
linearreg_preds = linear_reg_model.predict(X_test) # 테스트 데이터로 예측

submission['count'] = np.exp(linearreg_preds)    # 지수변환
submission.to_csv(sys.argv[1], index=False) # 파일로 저장
