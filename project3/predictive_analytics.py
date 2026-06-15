import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def create_synthetic_data():
    """Create a synthetic historical dataset with a trend, seasonality, and noise."""
    np.random.seed(42)
    days = np.arange(1, 366) # 1 year of data
    
    # y = base + trend + seasonality + noise
    base = 50
    trend = 0.5 * days
    seasonality = 10 * np.sin(2 * np.pi * days / 30) # Monthly seasonality
    noise = np.random.normal(0, 5, len(days))
    
    metric_value = base + trend + seasonality + noise
    
    dates = pd.date_range(start='2025-01-01', periods=len(days), freq='D')
    
    df = pd.DataFrame({
        'Date': dates,
        'DayIndex': days,
        'Value': metric_value
    })
    return df

def main():
    print("--- Predictive Analytics: Forecasting Future Trends ---")
    
    print("\n1. Loading and preprocessing historical dataset...")
    df = create_synthetic_data()
    
    # Simulate data cleaning
    print("Checking for missing values...")
    if df.isnull().sum().any():
        print("Missing values found. Dropping missing data...")
        df = df.dropna()
    else:
        print("No missing values found. Dataset is clean.")
        
    print("\nDataset Preview:")
    print(df.head())
    
    print("\n2. Splitting data into training and testing sets (80/20 split)...")
    # For time series forecasting, we typically don't shuffle to maintain temporal order
    X = df[['DayIndex']]
    y = df['Value']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    print(f"Training data points: {X_train.shape[0]}")
    print(f"Testing data points: {X_test.shape[0]}")
    
    print("\n3. Training the Predictive Model (Linear Regression)...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    print("\n4. Evaluating the Model Accuracy...")
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"R-squared (R2): {r2:.2f}")
    
    print("\n5. Visualizing the Predictions...")
    plt.figure(figsize=(12, 6))
    plt.scatter(X_train['DayIndex'], y_train, color='blue', label='Training Data (Historical)', alpha=0.5, s=10)
    plt.scatter(X_test['DayIndex'], y_test, color='green', label='Actual Test Data (Future)', alpha=0.5, s=10)
    plt.plot(X_test['DayIndex'], y_pred, color='red', linewidth=2, label='Model Predictions')
    
    plt.title('Trend Prediction using Linear Regression')
    plt.xlabel('Days (Index)')
    plt.ylabel('Metric Value (e.g., Sales, Users)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save the visualization to a file
    plot_filename = 'trend_prediction.png'
    plt.savefig(plot_filename, bbox_inches='tight')
    print(f"Prediction visualization saved as '{plot_filename}'.")
    
    # Optional: If running interactively, show the plot
    # plt.show()

if __name__ == "__main__":
    main()
