import dataloader as dl
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
#dataset
data = dl.read_data("data/raw/job_salary_prediction_dataset.csv")
data = dl.encode_data(data)
#Features / Targets
x = data.drop(columns=["salary"])
y = data["salary"]

#Train Test Split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

def linear_regression_model(x_train, y_train):
    #Model
    model = LinearRegression()
    model.fit(x_train, y_train)

    #Predictions
    y_pred = model.predict(x_test)

    #Evaluation
    print("R-squared:", r2_score(y_test, y_pred))
    print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
    print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
    print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred)))

def random_forest_model(x_train, y_train):
    #Model
    model = RandomForestRegressor()
    model.fit(x_train, y_train)

    #Predictions
    y_pred = model.predict(x_test)

    #Evaluation
    print("R-squared:", r2_score(y_test, y_pred))
    print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
    print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
    print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred)))

def XGBoost_model(x_train, y_train):
    #Model
    model = XGBRegressor()
    model.fit(x_train, y_train)

    #Predictions
    y_pred = model.predict(x_test)

    #Evaluation
    print("R-squared:", r2_score(y_test, y_pred))
    print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
    print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
    print("Root Mean Squared Error:", np.sqrt(mean_squared_error(y_test, y_pred)))

if __name__ == "__main__":
    # print("Linear Regression Model:")
    # linear_regression_model(x_train, y_train)
    # print("Random Forest Model:")
    # random_forest_model(x_train, y_train)
    print("XGBoost Model:")
    XGBoost_model(x_train, y_train)