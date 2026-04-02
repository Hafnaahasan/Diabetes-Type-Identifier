import joblib

# Load trained model
model = joblib.load("model.pkl")

def predict_diabetes(input_data):
    prediction = model.predict([input_data])
    
    if prediction[0] == 1:
        return "Diabetic"
    else:
        return "Not Diabetic"


# Example test
if __name__ == "__main__":
    # Sample input:
    # Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
    # BMI, DiabetesPedigreeFunction, Age
    
    sample = [2, 120, 70, 20, 79, 25.0, 0.5, 30]
    
    result = predict_diabetes(sample)
    print("Prediction:", result)