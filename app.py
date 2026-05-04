from flask import Flask, request, render_template
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open('model/productivity_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    study = float(request.form['study_hours'])
    sleep = float(request.form['sleep_hours'])
    distractions = float(request.form['distractions'])
    exercise = float(request.form['exercise'])

    prediction = model.predict([[study, sleep, distractions, exercise]])
    result = round(prediction[0], 2)

    # Productivity category
    if result >= 8:
        level = "High Productivity"
    elif result >= 5:
        level = "Moderate Productivity"
    else:
        level = "Low Productivity"

    return render_template('result.html', result=result, level=level)

if __name__ == '__main__':
    app.run(debug=True)