# train.py - synthetic regression pipeline
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

# synthetic data
np.random.seed(0)
X = np.random.rand(200,3) * 100
coef = np.array([2.5, -1.2, 0.9])
y = X.dot(coef) + np.random.randn(200) * 10

df = pd.DataFrame(X, columns=['feat1','feat2','feat3'])
df['price'] = y
df.to_csv('data.csv', index=False)

X_train, X_test, y_train, y_test = train_test_split(df[['feat1','feat2','feat3']], df['price'], test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)
print('MSE:', mean_squared_error(y_test, preds))
joblib.dump(model, 'model.joblib')
print('Model saved to model.joblib, synthetic data saved to data.csv')
