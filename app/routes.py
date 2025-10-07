from flask import Blueprint, render_template, request
import pickle
import pandas as pd
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # 👈 Prevent Tkinter GUI errors
import matplotlib.pyplot as plt
import io
import base64


main = Blueprint('main', __name__)

# Load trained model
with open('app/model/stock_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load dataset
data = pd.read_csv('data/stock prices.csv')
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data.dropna(subset=['Date', 'Close'], inplace=True)

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input date
        date_str = request.form['date']
        print("Date received:", date_str)
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')

        # Prepare features
        features = pd.DataFrame([[date_obj.day, date_obj.month, date_obj.year]],
                                columns=['Day', 'Month', 'Year'])

        # Predict price
        prediction = float(model.predict(features)[0])
        print("Prediction result:", prediction)

        # Create plot safely
        plt.figure(figsize=(10, 5))
        plt.plot(data['Date'], data['Close'], label='Historical Prices', color='blue')
        plt.scatter([pd.Timestamp(date_obj)], [prediction], color='red', label='Predicted Price')

        # Formatting
        plt.xlabel('Date')
        plt.ylabel('Close Price')
        plt.title('Stock Price Prediction')
        plt.legend()
        plt.tight_layout()

        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        img_bytes = buf.getvalue()
        buf.close()
        plt.close()

        # Encode properly
        plot_data = base64.b64encode(img_bytes).decode('utf-8')

        return render_template('index.html', prediction=f"${prediction:.2f}", plot_data=plot_data)

    except Exception as e:
        print("Error:", e)
        return render_template('index.html', prediction=f"Error: {str(e)}")
