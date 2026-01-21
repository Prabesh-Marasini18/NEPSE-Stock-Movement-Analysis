from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import joblib
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import os
import json
from datetime import datetime
import io
import base64
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Create Flask app with proper static folder configuration
app = Flask(__name__, static_folder='static', static_url_path='/static', template_folder='templates')

# Load data and models
try:
    df = pd.read_csv("Stock Movement Dataset.csv")
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Preprocessing
    df = df.ffill()
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in numeric_cols:
        df[col] = df[col].astype(str).str.replace(',', '', regex=True).astype(float)
    
    # Feature Engineering
    df['Return'] = df['Close'].pct_change()
    df['MA_5'] = df['Close'].rolling(5, min_periods=5).mean()
    df['MA_10'] = df['Close'].rolling(10, min_periods=10).mean()
    df['EMA_10'] = df['Close'].ewm(span=10, adjust=False).mean()
    df['Volatility'] = df['Return'].rolling(5, min_periods=5).std()
    
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14, min_periods=14).mean()
    avg_loss = loss.rolling(14, min_periods=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    rolling_std = df['Close'].rolling(10, min_periods=10).std()
    df['BB_upper'] = df['MA_10'] + 2 * rolling_std
    df['BB_lower'] = df['MA_10'] - 2 * rolling_std
    
    # Calculate MACD (Moving Average Convergence Divergence)
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    
    # Calculate Stochastic Oscillator (14-period)
    low_14 = df['Low'].rolling(14, min_periods=14).min()
    high_14 = df['High'].rolling(14, min_periods=14).max()
    df['Stochastic_K'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14))
    df['Stochastic_D'] = df['Stochastic_K'].rolling(3, min_periods=3).mean()
    
    # Calculate ATR (Average True Range)
    df['TR'] = np.maximum(
        df['High'] - df['Low'],
        np.maximum(
            abs(df['High'] - df['Close'].shift(1)),
            abs(df['Low'] - df['Close'].shift(1))
        )
    )
    df['ATR'] = df['TR'].rolling(14, min_periods=14).mean()
    
    df = df.iloc[14:].reset_index(drop=True)
    
    print("[OK] Data loaded and processed successfully")
except Exception as e:
    print(f"Error loading data: {e}")

# Load trained models
try:
    best_model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    features_cols = joblib.load("features.pkl")
    
    # Load all models for ensemble voting (if available)
    models = {}
    try:
        models['LogisticRegression'] = joblib.load("model_lr.pkl")
    except:
        models['LogisticRegression'] = best_model
    
    try:
        models['RandomForest'] = joblib.load("model_rf.pkl")
    except:
        models['RandomForest'] = best_model
    
    try:
        models['SVM'] = joblib.load("model_svm.pkl")
    except:
        models['SVM'] = best_model
    
    # Try to load model metrics, if not available use defaults
    try:
        model_metrics = joblib.load("model_metrics.pkl")
        print("[OK] Model metrics loaded successfully")
    except:
        print("⚠️  Model metrics file not found, using default values")
        model_metrics = {
            "best_model": "Random Forest",
            "best_model_accuracy": 62.04,
            "models": [
                {"name": "Random Forest", "accuracy": 62.04},
                {"name": "Logistic Regression", "accuracy": 54.17},
                {"name": "Support Vector Machine", "accuracy": 48.15}
            ],
            "baseline_accuracy": 52.78,
            "cv_mean_accuracy": 52.32,
            "cv_std": 5.2,
            "total_features": len(features_cols) if features_cols else 13,
            "training_samples": 0,
            "testing_samples": 0
        }
    
    print("[OK] Models loaded successfully")
    print(f"[OK] Using model: {model_metrics['best_model']} ({model_metrics['best_model_accuracy']}%)")
except Exception as e:
    print(f"ERROR: Failed to load models: {e}")
    best_model = None
    model_metrics = None
    models = {'RandomForest': None, 'LogisticRegression': None, 'SVM': None}


def create_figure_as_base64(fig):
    """Convert matplotlib figure to base64 string"""
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight', dpi=80)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close(fig)
    return plot_url


def generate_prediction(horizon, user_date):
    """Generate prediction with all visualizations"""
    try:
        # Parse date
        user_date = pd.to_datetime(user_date, errors='coerce')
        
        if pd.isna(user_date):
            return {"error": "Invalid date format"}
        
        available_data = df[df['Date'] <= user_date].copy()
        
        if available_data.empty:
            return {"error": "No data available before this date"}
        
        # Get last day
        last_day = available_data.iloc[-1]
        
        # Check if all required features exist
        missing_features = [f for f in features_cols if f not in last_day.index]
        if missing_features:
            return {"error": f"Missing features: {missing_features}"}
        
        # Create input features
        input_features = last_day[features_cols].to_frame().T
        scaled_features = scaler.transform(input_features) if scaler else input_features
        
        # Make prediction
        prediction = best_model.predict(scaled_features)[0]
        probability = best_model.predict_proba(scaled_features)[0]
        
        # Determine prediction based on highest probability
        prediction_value = "UP" if probability[1] > probability[0] else "DOWN"
        
        # Ensemble Voting - Get predictions from all models
        ensemble_predictions = {}
        if models and best_model:
            for name, model in models.items():
                try:
                    if model:
                        pred = model.predict(scaled_features)[0]
                        prob = model.predict_proba(scaled_features)[0]
                        ensemble_predictions[name] = {
                            "prediction": "UP" if prob[1] > prob[0] else "DOWN",
                            "confidence_up": float(prob[1] * 100),
                            "confidence_down": float(prob[0] * 100)
                        }
                except:
                    pass
        
        # If ensemble is empty, use best model
        if not ensemble_predictions:
            ensemble_predictions = {
                "Best Model": {
                    "prediction": prediction_value,
                    "confidence_up": float(probability[1] * 100),
                    "confidence_down": float(probability[0] * 100)
                }
            }
        
        # Calculate Risk Assessment Metrics
        current_price = float(last_day['Close'])
        atr = float(last_day['ATR']) if not pd.isna(last_day['ATR']) else current_price * 0.02
        
        # Stop Loss and Take Profit based on ATR
        if prediction_value == "UP":
            stop_loss = current_price - (2 * atr)
            take_profit = current_price + (4 * atr)
        else:
            stop_loss = current_price + (2 * atr)
            take_profit = current_price - (4 * atr)
        
        risk = abs(current_price - stop_loss)
        reward = abs(take_profit - current_price)
        risk_reward_ratio = reward / risk if risk > 0 else 0
        
        # Additional Indicators
        macd = float(last_day['MACD']) if not pd.isna(last_day['MACD']) else 0
        macd_signal = float(last_day['MACD_Signal']) if not pd.isna(last_day['MACD_Signal']) else 0
        stochastic_k = float(last_day['Stochastic_K']) if not pd.isna(last_day['Stochastic_K']) else 50
        stochastic_d = float(last_day['Stochastic_D']) if not pd.isna(last_day['Stochastic_D']) else 50
        
        result = {
            "prediction": prediction_value,
            "confidence_up": float(probability[1] * 100),
            "confidence_down": float(probability[0] * 100),
            "prediction_date": last_day['Date'].strftime('%Y-%m-%d'),
            "prediction_horizon": int(horizon),
            "market_condition": "Bullish" if last_day['Close'] > last_day['MA_10'] else "Bearish",
            "volatility_warning": bool(last_day['Volatility'] > df['Volatility'].mean()),
            "current_price": current_price,
            "ma10": float(last_day['MA_10']),
            "rsi": float(last_day['RSI']),
            # Risk Assessment
            "stop_loss": round(stop_loss, 2),
            "take_profit": round(take_profit, 2),
            "risk_reward_ratio": round(risk_reward_ratio, 2),
            "atr": round(atr, 2),
            # Additional Indicators
            "macd": round(macd, 4),
            "macd_signal": round(macd_signal, 4),
            "stochastic_k": round(stochastic_k, 2),
            "stochastic_d": round(stochastic_d, 2),
            # Ensemble Voting
            "ensemble_predictions": ensemble_predictions
        }
        
        # Generate graphs
        graphs = {}
        
        # 1. Prediction Confidence Chart
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ['#d32f2f' if prediction_value == "UP" else '#388e3c', '#388e3c' if prediction_value == "UP" else '#d32f2f']
        bars = ax.bar(['DOWN', 'UP'], [probability[0]*100, probability[1]*100], color=colors, alpha=0.7)
        ax.set_ylabel('Probability (%)', fontsize=11, fontweight='bold')
        ax.set_title('Prediction Confidence', fontsize=13, fontweight='bold')
        ax.set_ylim(0, 100)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
        plt.tight_layout()
        graphs['confidence'] = create_figure_as_base64(fig)
        
        # 2. Timeline Graph (Last 30 Days)
        fig, ax = plt.subplots(figsize=(10, 5))
        last_30 = available_data.tail(30)
        ax.plot(last_30['Date'], last_30['Close'], label='NEPSE Close', linewidth=2, color='#1976d2')
        ax.plot(last_30['Date'], last_30['MA_10'], linestyle='--', label='MA_10', linewidth=1.5, color='#f57c00')
        ax.axvline(last_day['Date'], color='red', linestyle='--', linewidth=2, label='Prediction Date', alpha=0.7)
        
        pred_color = '#388e3c' if prediction == 1 else '#d32f2f'
        ax.axvspan(last_day['Date'], last_day['Date'] + pd.Timedelta(days=horizon),
                  alpha=0.15, color=pred_color, label='Prediction Window')
        
        ax.axhline(y=last_day['Close'], color='gray', linestyle=':', alpha=0.5)
        ax.set_xlabel('Date', fontweight='bold')
        ax.set_ylabel('Index Value', fontweight='bold')
        ax.set_title('Last 30 Days NEPSE Timeline', fontsize=13, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        graphs['timeline'] = create_figure_as_base64(fig)
        
        # 3. RSI Indicator
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(last_30['Date'], last_30['RSI'], label='RSI', color='#1976d2', linewidth=2)
        ax.axhline(y=70, color='red', linestyle='--', alpha=0.5, label='Overbought (70)')
        ax.axhline(y=30, color='green', linestyle='--', alpha=0.5, label='Oversold (30)')
        ax.fill_between(last_30['Date'], 30, 70, alpha=0.1, color='gray')
        ax.set_ylabel('RSI', fontweight='bold')
        ax.set_title('Relative Strength Index (RSI)', fontsize=13, fontweight='bold')
        ax.set_ylim(0, 100)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        graphs['rsi'] = create_figure_as_base64(fig)
        
        # 4. Bollinger Bands
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(last_30['Date'], last_30['Close'], label='Close Price', color='#1976d2', linewidth=2)
        ax.plot(last_30['Date'], last_30['MA_10'], label='MA_10', color='#f57c00', linestyle='--')
        ax.plot(last_30['Date'], last_30['BB_upper'], label='BB Upper', color='red', linestyle=':', alpha=0.7)
        ax.plot(last_30['Date'], last_30['BB_lower'], label='BB Lower', color='green', linestyle=':', alpha=0.7)
        ax.fill_between(last_30['Date'], last_30['BB_upper'], last_30['BB_lower'], alpha=0.1, color='gray')
        ax.set_ylabel('Price', fontweight='bold')
        ax.set_title('Bollinger Bands', fontsize=13, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        graphs['bollinger'] = create_figure_as_base64(fig)
        
        # 5. Volume Analysis
        fig, ax = plt.subplots(figsize=(10, 4))
        colors = ['green' if last_30['Close'].iloc[i] >= last_30['Close'].iloc[i-1] else 'red' 
                 for i in range(1, len(last_30))]
        colors = ['gray'] + colors
        ax.bar(last_30['Date'], last_30['Volume'], color=colors, alpha=0.7)
        ax.set_ylabel('Volume', fontweight='bold')
        ax.set_title('Trading Volume', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45)
        plt.tight_layout()
        graphs['volume'] = create_figure_as_base64(fig)
        
        result['graphs'] = graphs
        return result
        
    except Exception as e:
        print(f"ERROR in generate_prediction: {str(e)}")
        return {"error": f"Prediction error: {str(e)}"}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/history-page')
def history_page():
    return render_template('history.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        horizon = int(data.get('horizon'))
        prediction_date = data.get('date')
        
        if not prediction_date or horizon <= 0:
            return jsonify({"error": "Invalid input"}), 400
        
        if best_model is None:
            return jsonify({"error": "Model not loaded. Please ensure best_model.pkl exists in the app directory."}), 500
        
        result = generate_prediction(horizon, prediction_date)
        
        if "error" in result:
            return jsonify(result), 400
        
        return jsonify(result)
    
    except Exception as e:
        print(f"ERROR in /predict: {str(e)}")
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route('/model-info')
def model_info():
    """Return model performance information"""
    try:
        if model_metrics is None:
            return jsonify({"error": "Model metrics not loaded"}), 500
        
        # Return actual model information from loaded metrics
        info = {
            "best_model": model_metrics["best_model"],
            "accuracy": f"{model_metrics['best_model_accuracy']}%",
            "models": model_metrics["models"],
            "baseline_accuracy": f"{model_metrics['baseline_accuracy']}%",
            "cv_mean": f"{model_metrics['cv_mean_accuracy']}%",
            "cv_std": f"{model_metrics['cv_std']}%",
            "features": model_metrics["total_features"],
            "training_samples": model_metrics["training_samples"],
            "testing_samples": model_metrics["testing_samples"]
        }
        return jsonify(info)
    except Exception as e:
        return jsonify({"error": f"Could not load model info: {str(e)}"}), 500

# Prediction History endpoint
@app.route('/save-prediction', methods=['POST'])
def save_prediction():
    """Save prediction to history"""
    try:
        data = request.json
        
        # Load existing history
        history_file = 'prediction_history.json'
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history = json.load(f)
        else:
            history = []
        
        # Add new prediction
        prediction_entry = {
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "prediction": data,
            "outcome": None  # Will be updated later
        }
        history.append(prediction_entry)
        
        # Save updated history
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
        
        return jsonify({"success": True, "message": "Prediction saved"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/history', methods=['GET'])
def get_history():
    """Get prediction history"""
    try:
        history_file = 'prediction_history.json'
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history = json.load(f)
            return jsonify({"predictions": history, "count": len(history)})
        else:
            return jsonify({"predictions": [], "count": 0})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Backtesting endpoint
@app.route('/backtest', methods=['GET'])
def backtest():
    """Run backtesting on historical data"""
    try:
        # Use last 20% of data for backtesting
        test_size = len(df) // 5
        df_backtest = df.iloc[-test_size:].reset_index(drop=True)
        
        correct_predictions = 0
        total_predictions = 0
        
        results = []
        
        # Iterate through test data
        for i in range(50, len(df_backtest)):
            # Get features for this point
            backtest_data = df_backtest.iloc[:i].reset_index(drop=True)
            
            # Select same features as training
            feature_data = backtest_data[selected_features].iloc[-1:].values
            
            # Make prediction
            prediction = best_model.predict(scaler.transform(feature_data))[0]
            probability = best_model.predict_proba(scaler.transform(feature_data))[0]
            
            # Get actual outcome (if price went up next day)
            if i + 1 < len(df_backtest):
                actual_direction = "UP" if df_backtest.iloc[i + 1]['Close'] > df_backtest.iloc[i]['Close'] else "DOWN"
                pred_direction = "UP" if probability[1] > probability[0] else "DOWN"
                
                is_correct = pred_direction == actual_direction
                if is_correct:
                    correct_predictions += 1
                total_predictions += 1
                
                results.append({
                    "date": str(df_backtest.iloc[i]['Date']),
                    "predicted": pred_direction,
                    "actual": actual_direction,
                    "correct": is_correct,
                    "confidence": float(max(probability) * 100)
                })
        
        accuracy = (correct_predictions / total_predictions * 100) if total_predictions > 0 else 0
        
        return jsonify({
            "backtest_accuracy": round(accuracy, 2),
            "correct_predictions": correct_predictions,
            "total_predictions": total_predictions,
            "results": results[-50:]  # Return last 50 results
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
