from flask import Flask, request, jsonify, render_template, redirect, url_for, session
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from tensorflow.keras.models import load_model

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash

# Flask App Setup
app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = 'your_secret_key_here'  # Change to a strong secret key before deployment

# Configure SQLite Database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///fertilizer.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)


# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)  # Stored Hashed Password
    histories = db.relationship('RecommendationHistory', backref='user', lazy=True)


class RecommendationHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    temperature = db.Column(db.Float)
    humidity = db.Column(db.Float)
    moisture = db.Column(db.Float)
    nitrogen = db.Column(db.Float)
    phosphorus = db.Column(db.Float)
    potassium = db.Column(db.Float)
    soil_type = db.Column(db.String(100))
    crop_type = db.Column(db.String(100))
    recommendation = db.Column(db.String(100))
    confidence = db.Column(db.Float)


# Load the ML model, preprocessor, and label encoder
model = load_model("best_fertilizer_model.h5")
preprocessor = joblib.load("preprocessor (1).pkl")
fert_encoder = joblib.load("fertilizer_encoder (1).pkl")


# Utility function: Create default user on startup if not exists
def create_default_user():
    existing_user = User.query.filter_by(username='farmer').first()
    if existing_user is None:
        hashed_pw = generate_password_hash('12345')
        default_user = User(username='farmer', password=hashed_pw)
        db.session.add(default_user)
        db.session.commit()
        print("Default user 'farmer' created with password '12345'")
    else:
        print("Default user 'farmer' already exists.")


# Routes

@app.route('/')
def login():
    if session.get('logged_in'):
        return redirect(url_for('home'))
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        if not username or not password:
            return render_template('register.html', error="Username and password are required.")
        if User.query.filter_by(username=username).first():
            return render_template('register.html', error="Username already taken.")
        hashed_pw = generate_password_hash(password)
        user = User(username=username, password=hashed_pw)
        db.session.add(user)
        db.session.commit()
        return redirect(url_for('login'))
    else:
        return render_template('register.html')


@app.route('/login', methods=['POST'])
def do_login():
    data = request.form
    username = data.get('username').strip()
    password = data.get('password')
    user = User.query.filter_by(username=username).first()
    if user and check_password_hash(user.password, password):
        session['logged_in'] = True
        session['user_id'] = user.id
        session['username'] = user.username
        return redirect(url_for('home'))
    else:
        error = "Invalid username or password"
        return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/home')
def home():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template('home.html')


@app.route('/recommend')
def recommend():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template('recommendation.html')


@app.route('/carbon-footprint')
def carbon_footprint():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template('carbon-footprint.html')


@app.route('/history')
def history():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    user_id = session['user_id']
    records = RecommendationHistory.query.filter_by(user_id=user_id).order_by(RecommendationHistory.timestamp.desc()).all()
    return render_template('history.html', records=records)


@app.route('/predict', methods=['POST'])
def predict():
    if not session.get('logged_in'):
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json()
    try:
        # Create input dataframe in expected order
        input_df = pd.DataFrame([{
            'Nitrogen': float(data['Nitrogen']),
            'Phosphorus': float(data['Phosphorus']),
            'Potassium': float(data['Potassium']),
            'Moisture': float(data['Moisture']),
            'Temperature': float(data['Temperature']),
            'Humidity': float(data['Humidity']),
            'Soil Type': data['Soil Type'],
            'Crop Type': data['Crop Type']
        }])

        # Preprocess input as during training
        input_processed = preprocessor.transform(input_df)
        input_processed_reshaped = input_processed.reshape((1, 1, input_processed.shape[1]))

        # Predict
        prediction = model.predict(input_processed_reshaped)
        pred_class = np.argmax(prediction)
        confidence = float(prediction[0][pred_class])
        fertilizer_name = fert_encoder.inverse_transform([pred_class])[0]

        # Log recommendation to database
        rec = RecommendationHistory(
            user_id=session['user_id'],
            temperature=float(data['Temperature']),
            humidity=float(data['Humidity']),
            moisture=float(data['Moisture']),
            nitrogen=float(data['Nitrogen']),
            phosphorus=float(data['Phosphorus']),
            potassium=float(data['Potassium']),
            soil_type=data['Soil Type'],
            crop_type=data['Crop Type'],
            recommendation=fertilizer_name,
            confidence=confidence * 100
        )
        db.session.add(rec)
        db.session.commit()

        return jsonify({
            'recommendation': fertilizer_name,
            'confidence': round(confidence * 100, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Main entry point: create tables and default user, run app
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        create_default_user()
    app.run(debug=True)







