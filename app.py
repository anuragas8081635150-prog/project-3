from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model and encoders
model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from form
    eye_contact = request.form['eye_contact']
    phone_use = int(request.form['phone_use'])
    write_notes = request.form['write_notes']
    talking = int(request.form['talking'])
    yawning = int(request.form['yawning'])
    posture = request.form['posture']
    attendance = int(request.form['attendance'])

    # Encode categorical values
    eye_contact = encoders["eye_contact"].transform([eye_contact])[0]
    write_notes = encoders["write_notes"].transform([write_notes])[0]
    posture = encoders["posture"].transform([posture])[0]

    # Prepare input
    input_data = [[eye_contact, phone_use, write_notes, talking, yawning, posture, attendance]]

    # Prediction
    prediction = model.predict(input_data)
    result = encoders["attentive"].inverse_transform(prediction)

    return render_template('index.html', prediction_text=f"Student is: {result[0]}")

if __name__ == "__main__":
    app.run(debug=True)