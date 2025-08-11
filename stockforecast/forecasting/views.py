import pandas as pd
from django.shortcuts import render, HttpResponse, redirect
from django.contrib import messages
from django.contrib.auth import login as auth_login, logout as auth_logout
from django.views.decorators.http import require_http_methods
from django.core.exceptions import ValidationError
from .forms import CustomUserCreationForm, UploadFileForm
import logging
import tempfile
import os
from io import StringIO, BytesIO
from django.contrib.auth.decorators import login_required
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from prophet import Prophet
import base64
from datetime import datetime, timedelta
from django.contrib.auth import authenticate
import traceback

logger = logging.getLogger(__name__)

# Constants
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB
ALLOWED_EXTENSIONS = ['.csv', '.xlsx', '.xls']
MIN_DATA_POINTS = 30

# Forecasting functions
def mape(y_true, y_pred):
    with np.errstate(divide='ignore', invalid='ignore'):
        errors = np.abs((y_true - y_pred) / y_true)
        errors = errors[~np.isnan(errors)]
        errors = errors[~np.isinf(errors)]
        return np.mean(errors) * 100 if len(errors) > 0 else 0

def prediction_accuracy(y_true, y_pred, threshold=0.05):
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_errors = np.abs((y_true - y_pred) / y_true)
        valid_mask = ~np.isnan(relative_errors) & ~np.isinf(relative_errors)
        relative_errors = relative_errors[valid_mask]
        y_true = y_true[valid_mask]
        
        if len(y_true) == 0:
            return 0, np.array([False]*len(valid_mask))
        
        correct = relative_errors <= threshold
        return np.mean(correct) * 100, correct

def run_forecast_on_df(df, future_days=1):
    try:
        # Normalize column names
        df.columns = [col.strip().lower() for col in df.columns]
        
        # Map common column names to standard names
        col_mapping = {
            'date': ['date', 'datetime', 'time', 'timestamp'],
            'ltp': ['ltp', 'close', 'closing price', 'last traded price', 'price', 'last price']
        }
        
        # Find matching columns
        date_match = next((col for col in df.columns if any(key in col for key in col_mapping['date'])), None)
        price_match = next((col for col in df.columns if any(key in col for key in col_mapping['ltp'])), None)
        
        if not date_match:
            raise ValueError("No valid date column found in the dataset")
        if not price_match:
            raise ValueError("No valid price column found in the dataset")
        
        # Rename columns to standard names
        df = df.rename(columns={date_match: 'date', price_match: 'ltp'})
        
        # Convert and clean date column
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date', 'ltp'])
        df = df.sort_values('date')
        
        if len(df) < MIN_DATA_POINTS:
            raise ValueError(f"Insufficient data points. Minimum {MIN_DATA_POINTS} required, found {len(df)}")
        
        # Continue with forecasting logic
        df_daily = df.set_index('date').resample('D').ffill().reset_index()
        df_daily = df_daily[df_daily['date'].dt.dayofweek != 5]  # Remove Saturdays
        df_daily['is_friday'] = (df_daily['date'].dt.dayofweek == 4).astype(int)

        split_idx = max(10, int(len(df_daily) * 0.8))
        train_df = df_daily.iloc[:split_idx]
        test_df = df_daily.iloc[split_idx:]
        last_price = df_daily['ltp'].iloc[-1]

        scaler = MinMaxScaler()
        train_scaled = scaler.fit_transform(train_df[['ltp']])
        test_scaled = scaler.transform(test_df[['ltp']])

        def create_sequences(data, seq_len):
            x, y = [], []
            for i in range(len(data)-seq_len):
                x.append(data[i:i+seq_len])
                y.append(data[i+seq_len])
            return np.array(x), np.array(y)

        seq_length = min(10, len(train_scaled) - 1)
        if seq_length < 2:
            raise ValueError("Insufficient data for sequence creation")
            
        x_train, y_train = create_sequences(train_scaled, seq_length)

        model = Sequential([
            LSTM(50, activation='relu', input_shape=(seq_length, 1)),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(x_train, y_train, epochs=20, verbose=0)

        lstm_preds_test = []
        last_seq = train_scaled[-seq_length:]
        for i in range(len(test_df)):
            pred = model.predict(last_seq.reshape(1, seq_length, 1), verbose=0)
            lstm_preds_test.append(pred[0,0])
            last_seq = np.append(last_seq, test_scaled[i]).reshape(-1,1)[-seq_length:]
        lstm_preds_test = scaler.inverse_transform(np.array(lstm_preds_test).reshape(-1,1)).flatten()

        prophet_train = train_df[['date', 'ltp']].rename(columns={'date': 'ds', 'ltp': 'y'})
        prophet = Prophet(daily_seasonality=True)
        prophet.fit(prophet_train)

        future_test = test_df[['date']].rename(columns={'date': 'ds'})
        prophet_forecast = prophet.predict(future_test)
        prophet_preds_test = prophet_forecast['yhat'].values

        actual_test = test_df['ltp'].values

        if len(actual_test) > 0:
            lstm_rmse = np.sqrt(mean_squared_error(actual_test, lstm_preds_test))
            prophet_rmse = np.sqrt(mean_squared_error(actual_test, prophet_preds_test))
            lstm_mae = mean_absolute_error(actual_test, lstm_preds_test)
            prophet_mae = mean_absolute_error(actual_test, prophet_preds_test)
            lstm_mape = mape(actual_test, lstm_preds_test)
            prophet_mape = mape(actual_test, prophet_preds_test)

            lstm_acc_pct, lstm_acc_flags = prediction_accuracy(actual_test, lstm_preds_test)
            prophet_acc_pct, prophet_acc_flags = prediction_accuracy(actual_test, prophet_preds_test)
        else:
            # Default metrics if test data is insufficient
            lstm_rmse = lstm_mae = lstm_mape = lstm_acc_pct = 0
            prophet_rmse = prophet_mae = prophet_mape = prophet_acc_pct = 0
            lstm_acc_flags = np.array([])
            prophet_acc_flags = np.array([])

        test_df = test_df.copy()
        test_df['LSTM_Pred'] = lstm_preds_test
        test_df['Prophet_Pred'] = prophet_preds_test
        test_df['LSTM_Accurate'] = np.where(lstm_acc_flags, "✅", "❌")
        test_df['Prophet_Accurate'] = np.where(prophet_acc_flags, "✅", "❌")

        # Predict future
        last_seq_full = scaler.transform(df_daily[['ltp']])[-seq_length:]
        future_preds_lstm = []
        for _ in range(future_days):
            pred = model.predict(last_seq_full.reshape(1, seq_length, 1), verbose=0)
            future_preds_lstm.append(pred[0,0])
            last_seq_full = np.append(last_seq_full, pred).reshape(-1,1)[-seq_length:]
        future_preds_lstm = scaler.inverse_transform(np.array(future_preds_lstm).reshape(-1,1)).flatten()

        last_date = df_daily['date'].max()
        future_dates = []
        current_date = last_date + timedelta(days=1)
        while len(future_dates) < future_days:
            if current_date.weekday() != 5:  # Skip Saturdays
                future_dates.append(current_date)
            current_date += timedelta(days=1)

        future_df = pd.DataFrame({'ds': future_dates})
        forecast = prophet.predict(future_df)

        combined_signal = (0.5 * future_preds_lstm) + (0.5 * forecast['yhat'].values)

        signals = []
        for price in combined_signal:
            if price > last_price * 1.01:  # 1% threshold for profit
                signals.append("Profit ↑")
            elif price < last_price * 0.99:  # 1% threshold for loss
                signals.append("Loss ↓")
            else:
                signals.append("Neutral →")

        result_df = pd.DataFrame({
            'Date': future_dates,
            'LSTM_Pred': future_preds_lstm,
            'Prophet_Pred': forecast['yhat'].values,
            'Combined': combined_signal,
            'Signal': signals
        })

        # Plot
        plt.figure(figsize=(12,6))
        plt.plot(df_daily['date'], df_daily['ltp'], label='Actual', color='blue')
        
        if len(test_df) > 0:
            plt.plot(test_df['date'], lstm_preds_test, label='LSTM Test', color='green')
            plt.plot(test_df['date'], prophet_preds_test, label='Prophet Test', color='orange')
        
        plt.plot(result_df['Date'], result_df['Combined'], 'ro-', label='Future Forecast')
        plt.axvline(x=last_date, linestyle='--', color='gray', label='Forecast Start')
        plt.title("Stock Forecast: Next 60 Trading Days")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()

        buf = BytesIO()
        plt.savefig(buf, format='png')
        plt.close()
        plot_data = base64.b64encode(buf.getbuffer()).decode("ascii")
        plot_url = f"data:image/png;base64,{plot_data}"

        metrics = {
            'LSTM': {'RMSE': lstm_rmse, 'MAE': lstm_mae, 'MAPE': lstm_mape, 'Accuracy_5pct': lstm_acc_pct},
            'Prophet': {'RMSE': prophet_rmse, 'MAE': prophet_mae, 'MAPE': prophet_mape, 'Accuracy_5pct': prophet_acc_pct}
        }

        return result_df, plot_url, metrics, test_df

    except Exception as e:
        logger.error(f"Forecasting error: {str(e)}\n{traceback.format_exc()}")
        raise

@require_http_methods(["GET"])
def home(request):
    return render(request, 'forecasting/home.html') 

def validate_file_extension(filename):
    if not any(filename.lower().endswith(ext) for ext in ALLOWED_EXTENSIONS):
        raise ValidationError("Unsupported file format. Please upload CSV or Excel files.")

@login_required
@require_http_methods(["GET", "POST"])
def upload_file(request):
    if request.method == 'POST':
        form = UploadFileForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                uploaded_file = request.FILES['file']
                
                if uploaded_file.size > MAX_FILE_SIZE:
                    messages.error(request, f"File too large (max {MAX_FILE_SIZE//1024//1024}MB)")
                    return redirect('forecasting:upload')
                
                try:
                    validate_file_extension(uploaded_file.name)
                except ValidationError as e:
                    messages.error(request, str(e))
                    return redirect('forecasting:upload')

                with tempfile.NamedTemporaryFile(delete=False) as tmp:
                    for chunk in uploaded_file.chunks():
                        tmp.write(chunk)
                    tmp_path = tmp.name

                try:
                    if uploaded_file.name.endswith('.csv'):
                        df = pd.read_csv(tmp_path)
                    else:
                        df = pd.read_excel(tmp_path)
                    
                    if df.empty:
                        messages.error(request, "Uploaded file contains no data")
                        return redirect('forecasting:upload')
                    
                    # Run the forecasting
                    result_df, plot_url, metrics, test_df = run_forecast_on_df(
                        df, 
                        future_days=60
                    )
                    
                    # Convert dates to strings for serialization
                    result_df['Date'] = result_df['Date'].dt.strftime('%Y-%m-%d')
                    
                    # Prepare results for display
                    csv_content = result_df.to_csv(index=False)
                    
                    # Create HTML table for results
                    result_table = result_df.to_html(
                        classes='table table-striped table-dark table-hover', 
                        index=False,
                        border=0,
                        float_format='%.2f',
                        escape=False
                    )
                    
                    # Add signal styling
                    result_table = result_table.replace('>Profit ↑<', ' class="signal-profit">Profit ↑<')
                    result_table = result_table.replace('>Loss ↓<', ' class="signal-loss">Loss ↓<')
                    result_table = result_table.replace('>Neutral →<', ' class="signal-neutral">Neutral →<')
                    
                    # Prepare session data
                    request.session['result_data'] = {
                        'csv': csv_content,
                        'plot_url': plot_url,
                        'metrics': metrics,
                        'result_table': result_table,
                        'result_table_data': result_df.to_dict('records')
                    }
                    
                    return redirect('forecasting:result')

                except Exception as e:
                    logger.error(f"Processing error: {str(e)}\n{traceback.format_exc()}")
                    messages.error(request, f"Error processing file: {str(e)}")
                finally:
                    try:
                        os.unlink(tmp_path)
                    except:
                        pass

            except Exception as e:
                logger.error(f"Upload error: {str(e)}\n{traceback.format_exc()}")
                messages.error(request, "File upload failed. Please try again.")
        else:
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{field}: {error}")
    else:
        form = UploadFileForm()

    return render(request, 'forecasting/upload.html', {
        'form': form,
        'max_size': MAX_FILE_SIZE // 1024 // 1024,
        'allowed_extensions': ', '.join(ALLOWED_EXTENSIONS)
    })

@require_http_methods(["GET"])
def result_view(request):
    result_data = request.session.get('result_data')
    if not result_data:
        messages.warning(request, "No results to display. Please upload a file first.")
        return redirect('forecasting:upload')
    
    try:
        return render(request, 'forecasting/result.html', {
            'result_table': result_data.get('result_table', ''),
            'plot_url': result_data.get('plot_url', ''),
            'metrics': result_data.get('metrics', {}),
            'result_table_data': result_data.get('result_table_data', [])
        })
    except Exception as e:
        logger.error(f"Results display error: {str(e)}\n{traceback.format_exc()}")
        messages.error(request, f"Error displaying results: {str(e)}")
        return redirect('forecasting:upload')

@require_http_methods(["GET"])
def download_csv(request):
    result_data = request.session.get('result_data')
    if not result_data or 'csv' not in result_data:
        messages.warning(request, "No results available for download")
        return redirect('forecasting:upload')
    
    try:
        return HttpResponse(
            result_data['csv'], 
            content_type='text/csv',
            headers={'Content-Disposition': 'attachment; filename="stock_forecast_results.csv"'}
        )
    except Exception as e:
        logger.error(f"Download error: {str(e)}\n{traceback.format_exc()}")
        messages.error(request, "Error generating download")
        return redirect('forecasting:result')

def signup(request):
    if request.method == 'POST':
        form = CustomUserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            user.backend = 'django.contrib.auth.backends.ModelBackend'
            auth_login(request, user)
            messages.success(request, 'Registration successful!')
            return redirect('forecasting:upload')
        else:
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{field}: {error}")
    else:
        form = CustomUserCreationForm()
    return render(request, 'forecasting/signup.html', {'form': form})

@require_http_methods(["GET", "POST"])
def user_login(request):
    if request.user.is_authenticated:
        return redirect('forecasting:upload')

    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        next_url = request.POST.get('next', '')
        
        user = authenticate(request, username=username, password=password)
        
        if user is not None:
            auth_login(request, user)
            messages.success(request, f"Welcome back, {user.username}!")
            return redirect(next_url if next_url else 'forecasting:upload')
        else:
            messages.error(request, "Invalid username or password")
    
    return render(request, 'forecasting/login.html', {
        'next': request.GET.get('next', '')
    })

@require_http_methods(["GET"])
def user_logout(request):
    if request.user.is_authenticated:
        auth_logout(request)
        messages.success(request, "You have been logged out successfully")
    return redirect('forecasting:home')
