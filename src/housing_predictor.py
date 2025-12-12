import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def main():
    print("=== Housing Price Predictor ===")

    df = pd.read_csv("data/housing.csv")

    # Basic feature handling (latitude/longitude used as-is)
    X = df.drop("price", axis=1)
    y = df["price"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale numeric features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    preds = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"\nMSE: {mse:.2f}")
    print(f"R^2: {r2:.3f}")

    # Save model and scaler
    joblib.dump(model, "housing_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("\nSaved model as 'housing_model.pkl' and scaler as 'scaler.pkl'")

    # Example prediction on first test sample
    if len(X_test) > 0:
        sample = X_test.iloc[[0]]
        sample_scaled = scaler.transform(sample)
        pred_price = model.predict(sample_scaled)[0]
        print(f"\nExample prediction for first test sample: {pred_price:.2f} (true: {y_test.iloc[0]})")

if __name__ == "__main__":
    main()
