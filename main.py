from utils import load_data, preprocess_data
from model import train_model

def main():
    print("Loading data...")
    df = load_data("diabetes.csv")

    print("Preprocessing data...")
    X, y = preprocess_data(df)

    print("Training model...")
    model = train_model(X, y)

    print("\nModel saved as model.pkl")
    print("Project completed successfully!")

if __name__ == "__main__":
    main()
    
    #python -m streamlit run app.py