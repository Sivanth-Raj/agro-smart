import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# ---------- STEP 1: Load and Prepare Dataset ----------
def load_and_prepare_data(csv_path):
    try:
        df = pd.read_csv(csv_path) # Use the passed csv_path argument
    except FileNotFoundError:
        print(f"❌ Error: Dataset file not found at '{csv_path}'")
        return None, None, None, None, None, None, None, None
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None, None, None, None, None, None, None, None

    # Define features and target column names
    numerical_features = ['Nitrogen', 'Phosphorus', 'Potassium', 'Moisture', 'Temperature', 'Humidity']
    categorical_features = ['Soil Type', 'Crop Type']
    label = 'Fertilizer Name'

    # Check all columns exist
    required_columns = numerical_features + categorical_features + [label]
    for col in required_columns:
        if col not in df.columns:
            print(f"❌ Error: Missing required column in dataset: '{col}'")
            return None, None, None, None, None, None, None, None

    # Features (X), target (y)
    X = df[numerical_features + categorical_features]
    y_raw = df[label]

    # Preprocess: standardize numerics, one-hot categoricals
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    X_processed = preprocessor.fit_transform(X)
    joblib.dump(preprocessor, "preprocessor.pkl")

    # Encode target
    fert_encoder = LabelEncoder()
    y_encoded = fert_encoder.fit_transform(y_raw)
    y_cat = to_categorical(y_encoded)
    joblib.dump(fert_encoder, "fertilizer_encoder.pkl")

    return X_processed, y_cat, X_processed.shape[1], y_cat.shape[1], preprocessor, fert_encoder, y_encoded, X

# ---------- STEP 2: Build and Train Model ----------
def train_hybrid_model(X_train, y_train, input_dim, output_dim):
    X_train_reshaped = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    model = Sequential([
        LSTM(64, input_shape=(1, input_dim), return_sequences=False),
        Dropout(0.4),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(output_dim, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    checkpoint = ModelCheckpoint("best_fertilizer_model.h5", save_best_only=True, monitor='val_accuracy', mode='max')
    model.fit(
        X_train_reshaped, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    print("✅ Model trained and saved as 'best_fertilizer_model.h5'.")

# ---------- STEP 3: Recommend Fertilizer ----------
def recommend_fertilizer(input_data: dict, preprocessor, fert_encoder):
    if not os.path.exists("best_fertilizer_model.h5"):
        print("❌ No trained model found. Please train first!")
        return

    model = load_model("best_fertilizer_model.h5")
    input_df = pd.DataFrame([input_data])
    try:
        input_processed = preprocessor.transform(input_df)
    except Exception as e:
        print(f"❌ Error in preprocessing input: {e}")
        print("Please ensure your input data matches the original format.")
        return
    input_processed_reshaped = input_processed.reshape((input_processed.shape[0], 1, input_processed.shape[1]))
    prediction = model.predict(input_processed_reshaped)
    predicted_class = np.argmax(prediction)
    confidence = prediction[0][predicted_class]
    recommended_fertilizer = fert_encoder.inverse_transform([predicted_class])[0]
    print(f"\n🌱 Recommended Fertilizer: {recommended_fertilizer} (Confidence: {confidence:.2f})")

    if confidence < 0.5:
        print("⚠ Prediction confidence is low. You may be providing an input far out of the training data range.")

# ---------- STEP 4: Run Everything ----------
def main():
    # Automatically use the attached dataset if empty input
    default_csv = "Fertilizer_Prediction_gpt(1).csv" # Corrected filename
    if not os.path.exists(default_csv):
        print(f"❌ The required dataset '{default_csv}' is missing.")
        return

    print("\n📂 Hit ENTER to use 'Fertilizer_Prediction_gpt(1).csv' in the working folder.")
    dataset_path = input("Enter path to your fertilizer CSV dataset: ").strip()
    if not dataset_path:
        dataset_path = default_csv

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset file not found at '{dataset_path}'.")
        return

    X, y_cat, input_dim, output_dim, preprocessor, fert_encoder, y_encoded, X_original = load_and_prepare_data(dataset_path)
    if X is not None:
        # Split and train
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
        )
        train_hybrid_model(X_train, y_train, input_dim, output_dim)

        # ----------- USER INPUT -----------
        print("\n🔢 Enter soil and crop parameters for fertilizer recommendation:")
        while True:
            user_input = {}
            try:
                user_input['Nitrogen'] = float(input("Nitrogen (N): "))
                user_input['Phosphorus'] = float(input("Phosphorus (P): "))
                user_input['Potassium'] = float(input("Potassium (K): "))
                user_input['Moisture'] = float(input("Moisture (%): "))
                user_input['Temperature'] = float(input("Temperature (°C): "))
                user_input['Humidity'] = float(input("Humidity (%): "))
                user_input['Soil Type'] = input("Soil Type (e.g., Sandy, Loamy, Black): ").strip()
                user_input['Crop Type'] = input("Crop Type (e.g., Rice, Wheat, Maize): ").strip()
                recommend_fertilizer(user_input, preprocessor, fert_encoder)
            except ValueError:
                print("❌ Invalid input. Please enter correct numerical values.")
            except Exception as e:
                print(f"❌ Unexpected error: {e}")
            again = input("\nDo you want another recommendation? (yes/no): ").strip().lower()
            if again != "yes":
                break

if __name__ == "__main__":
    main()