import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
from datetime import datetime

# Load dataset
data = pd.read_csv('data/stock prices.csv')

# Convert and clean data
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')  # Convert invalid dates to NaT
data['Close'] = pd.to_numeric(data['Close'], errors='coerce')  # Convert invalid prices to NaN

# Drop any rows with missing values
data.dropna(subset=['Date', 'Close'], inplace=True)

# Extract features
data['Day'] = data['Date'].dt.day
data['Month'] = data['Date'].dt.month
data['Year'] = data['Date'].dt.year

# Prepare features and labels
X = data[['Day', 'Month', 'Year']]
y = data['Close']

# Verify there are no NaNs left
print("✅ Data cleaned. Training samples:", len(X))

# Train the model
model = LinearRegression()
model.fit(X, y)

# Save the trained model
with open('app/model/stock_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved successfully!")
