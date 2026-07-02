import os
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from xgboost import XGBRegressor

# Load California Housing Dataset
house_price_dataset = fetch_california_housing()

# Convert dataset to DataFrame
house_price_dataframe = pd.DataFrame(
    house_price_dataset.data,
    columns=house_price_dataset.feature_names
)

# Add target column
house_price_dataframe["Price"] = house_price_dataset.target
print(house_price_dataframe.head())
print(house_price_dataframe.shape)
print(house_price_dataframe.info())

# Split features and target
X = house_price_dataframe.drop("Price", axis=1)
Y = house_price_dataframe["Price"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", Y.shape)

# Split the dataset into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=2
)

print("\nTraining Features :", X_train.shape)
print("Testing Features  :", X_test.shape)
print("Training Target   :", Y_train.shape)
print("Testing Target    :", Y_test.shape)

# Create XGBoost Regressor
model = XGBRegressor(
    random_state=42
)

# Train the model
model.fit(X_train, Y_train)

print("\n Model Training Completed!")

# Prediction on Training Data
training_data_prediction = model.predict(X_train)

# Calculate R2 Score
r2 = r2_score(Y_train, training_data_prediction)

# Calculate Mean Absolute Error
mae = mean_absolute_error(Y_train, training_data_prediction)

print("\n========== Training Results ==========")
print(f"R2 Score : {r2:.4f}")
print(f"MAE      : {mae:.4f}")

# Prediction on Test Data
test_data_prediction = model.predict(X_test)

# Calculate R2 Score
test_r2 = r2_score(Y_test, test_data_prediction)

# Calculate Mean Absolute Error
test_mae = mean_absolute_error(Y_test, test_data_prediction)

print("\n========== Test Results ==========")
print(f"R2 Score : {test_r2:.4f}")
print(f"MAE      : {test_mae:.4f}")

# Create artifacts folder if it doesn't exist
os.makedirs("artifacts", exist_ok=True)

# Save the trained model
joblib.dump(model, "artifacts/model.pkl")

print("\n Model saved successfully!")