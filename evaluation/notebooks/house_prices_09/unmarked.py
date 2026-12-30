# Submitting From A Kernel, by dansbecker on Kaggle, version 9, licence Apache 2.0
# https://www.kaggle.com/code/dansbecker/submitting-from-a-kernel
# UNMARKED version: the notebook's code word for word, except for the file paths and
# random_state=0 in the random forest, where it was missing.
# Run it from the project folder.

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Read the data
train = pd.read_csv('evaluation/notebooks/house_prices_09/data/train.csv')

# pull data into target (y) and predictors (X)
train_y = train.SalePrice
predictor_cols = ['LotArea', 'OverallQual', 'YearBuilt', 'TotRmsAbvGrd']

# Create training predictors data
train_X = train[predictor_cols]

my_model = RandomForestRegressor(random_state=0)
my_model.fit(train_X, train_y)


# Read the test data
test = pd.read_csv('evaluation/notebooks/house_prices_09/data/test.csv')
# Treat the test data in the same way as training data. In this case, pull same columns.
test_X = test[predictor_cols]
# Use the model to make predictions
predicted_prices = my_model.predict(test_X)
# We will look at the predicted prices to ensure we have something sensible.
print(predicted_prices)


my_submission = pd.DataFrame({'Id': test.Id, 'SalePrice': predicted_prices})
# you could use any filename. We choose submission here
my_submission.to_csv('evidence/pilot/house_prices_09/submission.csv', index=False)
