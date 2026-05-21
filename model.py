import pandas as pd
from sklearn.linear_model import LinearRegression

def train_model(data):
    data['Date'] = pd.to_datetime(data['Date'])
    data['Month'] = data['Date'].dt.month

    X = data[['Month']]
    y = data['Revenue']

    model = LinearRegression()
    model.fit(X, y)

    return model

def predict_future(model, months):
    future_months = pd.DataFrame({'Month': months})
    predictions = model.predict(future_months)
    return predictions