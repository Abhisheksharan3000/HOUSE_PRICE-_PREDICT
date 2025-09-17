from flask import Flask, request, render_template_string
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

app = Flask(__name__)

# Load dataset and train model on 3 selected features
data = pd.read_csv(r'Boston (1).csv')
features_used = ['RM', 'LSTAT', 'PTRATIO']
X = data[features_used]
y = data['MEDV'] * 1.05  # 5% future price assumption
model = LinearRegression()
model.fit(X, y)

# Mumbai price scaling factor (approximate)
mumbai_multiplier = 9

# Enhanced HTML template with CSS styling
html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>House Price Predictor - Mumbai Scale</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.4.3/dist/css/bootstrap.min.css" rel="stylesheet" />
    <style>
        body {
            background: linear-gradient(135deg, #89f7fe 0%, #66a6ff 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
        }
        .card {
            background: white;
            border-radius: 20px;
            padding: 40px;
            max-width: 520px;
            width: 100%;
            box-shadow: 0 15px 30px rgba(0, 0, 0, 0.2);
            transition: all 0.3s ease-in-out;
        }
        .card:hover {
            box-shadow: 0 20px 40px rgba(102, 166, 255, 0.6);
            transform: translateY(-5px);
        }
        h2 {
            text-align: center;
            margin-bottom: 35px;
            font-weight: 700;
            color: #334d6e;
        }
        .form-label {
            font-weight: 600;
            color: #334d6e;
        }
        input[type='number'] {
            width: 100%;
            padding: 14px 16px;
            margin: 8px 0 25px 0;
            box-sizing: border-box;
            border-radius: 12px;
            border: 1.5px solid #aac7ff;
            font-size: 17px;
            transition: border-color 0.3s ease;
        }
        input[type='number']:focus {
            outline: none;
            border-color: #0047b3;
            box-shadow: 0 0 8px #6699ff;
        }
        .btn-primary {
            width: 100%;
            background: #0047b3;
            border: none;
            padding: 15px;
            font-size: 18px;
            font-weight: bold;
            border-radius: 14px;
            cursor: pointer;
            transition: background-color 0.3s ease;
        }
        .btn-primary:hover {
            background: #002d72;
        }
        .result {
            margin-top: 30px;
            background: #ecf5ff;
            padding: 22px;
            border-radius: 16px;
            font-size: 24px;
            font-weight: 900;
            color: #0047b3;
            text-align: center;
            box-shadow: 0 8px 25px rgba(102, 166, 255, 0.3);
        }
    </style>
</head>
<body>
    <div class="card shadow-sm">
        <h2>Predict Future House Price (Mumbai Scale)</h2>
        <form method="post" novalidate>
            <label for="RM" class="form-label">Average Number of Rooms (RM)</label>
            <input class="form-control" type="number" step="any" id="RM" name="RM" placeholder="e.g. 6.0" required>

            <label for="LSTAT" class="form-label">% Lower Status Population (LSTAT)</label>
            <input class="form-control" type="number" step="any" id="LSTAT" name="LSTAT" placeholder="e.g. 12.0" required>

            <label for="PTRATIO" class="form-label">Pupil-Teacher Ratio (PTRATIO)</label>
            <input class="form-control" type="number" step="any" id="PTRATIO" name="PTRATIO" placeholder="e.g. 18.0" required>

            <button type="submit" class="btn btn-primary mt-3">Predict Price</button>
        </form>
        {% if prediction %}
            <div class="result mt-4">
                Predicted Future Price:<br />
                <span>${{ prediction }}</span>
            </div>
        {% endif %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.4.3/dist/js/bootstrap.bundle.min.js"></script>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            RM = float(request.form['RM'])
            LSTAT = float(request.form['LSTAT'])
            PTRATIO = float(request.form['PTRATIO'])
            features = np.array([[RM, LSTAT, PTRATIO]])
            pred = model.predict(features)[0]
            adjusted_price = pred * mumbai_multiplier
            prediction = f"{adjusted_price:,.2f}"
        except Exception as e:
            prediction = f"Error: {str(e)}"
    return render_template_string(html_template, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
