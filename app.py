from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np
import os

app = Flask('motor_monitor')

# تحميل الموديل
MODEL_PATH = os.path.join(os.getcwd(), 'motor_ai_model.pkl')
model = joblib.load(MODEL_PATH)

# تخزين آخر قراءة لعرضها على الداشبورد
latest_data = {
    "temp_c": 0.0,
    "current_a": 0.0,
    "vibration": 0.0,
    "status": "Waiting for sensor data...",
    "failure": 0
}

# تصميم صفحة الداشبورد
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta http-equiv="refresh" content="3">
    <title>Motor Predictive Maintenance</title>
    <style>
        body { font-family: Arial, sans-serif; background: #0f172a; color: white; text-align: center; padding: 30px; }
        .container { max-width: 700px; margin: auto; }
        .cards { display: flex; justify-content: space-around; gap: 15px; margin: 30px 0; }
        .card { background: #1e293b; padding: 20px; border-radius: 12px; flex: 1; border: 1px solid #334155; }
        .val { font-size: 28px; font-weight: bold; color: #38bdf8; margin-top: 10px; }
        .status-box { padding: 20px; border-radius: 12px; font-size: 24px; font-weight: bold; }
        .normal { background: #065f46; color: #6ee7b7; }
        .abnormal { background: #7f1d1d; color: #fca5a5; }
        .waiting { background: #334155; color: #cbd5e1; }
    </style>
</head>
<body>
    <div class="container">
        <h1>⚙️ Motor Remote Monitoring</h1>
        <div class="cards">
            <div class="card"><div>🌡️ Temperature</div><div class="val">{{ data.temp_c }} °C</div></div>
            <div class="card"><div>⚡ Current</div><div class="val">{{ data.current_a }} A</div></div>
            <div class="card"><div>📳 Vibration</div><div class="val">{{ data.vibration }}</div></div>
        </div>
        <div class="status-box {{ 'abnormal' if data.failure == 1 else ('normal' if 'Normal' in data.status else 'waiting') }}">
            AI Status: {{ data.status }}
        </div>
    </div>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(DASHBOARD_HTML, data=latest_data)

@app.route('/predict', methods=['POST'])
def predict():
    global latest_data
    data = request.json
    temp_c = float(data.get('temp_c', 25.0))
    current_a = float(data.get('current_a', 0.5))
    vib_val = float(data.get('vibration', 0.0))
    
    # تجهيز المدخلات للموديل
    air_temp = 300.0
    proc_temp = temp_c + 273.15
    torque = current_a * 40.0
    rpm = 1500.0 - (vib_val * 100.0)
    temp_diff = proc_temp - air_temp
    power = torque * (rpm * 2 * np.pi / 60)
    
    features = np.array([[air_temp, proc_temp, rpm, torque, temp_diff, power]])
    prediction = model.predict(features)
    pred_val = int(prediction)
    
    status = "Abnormal (Alert!)" if pred_val == 1 else "Normal"
    
    # تحديث بيانات الداشبورد
    latest_data = {
        "temp_c": round(temp_c, 2),
        "current_a": round(current_a, 2),
        "vibration": round(vib_val, 2),
        "status": status,
        "failure": pred_val
    }
    
    return jsonify({
        "status": status,
        "failure": pred_val
    })
