from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the model securely
model_path = os.path.join(os.path.dirname(__file__), 'model', 'wine_cultivar_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Get data from form
            # We use float() because chemical properties are decimals
            features = {
                'alcohol': float(request.form['alcohol']),
                'magnesium': float(request.form['magnesium']),
                'flavanoids': float(request.form['flavanoids']),
                'color_intensity': float(request.form['color_intensity']),
                'hue': float(request.form['hue']),
                'proline': float(request.form['proline'])
            }

            # 2. Create DataFrame (Pipeline requires named columns)
            input_df = pd.DataFrame([features])

            # 3. Predict
            # The model outputs 0, 1, or 2
            prediction_idx = model.predict(input_df)[0]
            
            # Map 0, 1, 2 to real names
            cultivars = ["Cultivar 1 (Barolo)", "Cultivar 2 (Grignolino)", "Cultivar 3 (Barbera)"]
            result_text = cultivars[prediction_idx]

            return render_template('index.html', 
                                   prediction_text=f"Origin: {result_text}")
        
        except Exception as e:
            return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    # PRODUCTION SETTINGS (For Render)
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)