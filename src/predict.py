import joblib
import os
import sys
import pandas as pd


def load_model():
    project_root = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(project_root, "outputs", "house_price_model.joblib")
    return joblib.load(model_path)


def predict(sample_dict, model):
    df = pd.DataFrame([sample_dict])
    prediction = model.predict(df)
    return float(prediction[0])


def main():
    """
    Example usage:
    python src/predict.py 8.3 41 6.98 1.02 322 2.55 37.88 -122.23
    """
    if len(sys.argv) != 9:
        print("Usage:")
        print(
            "python src/predict.py "
            "<MedInc> <HouseAge> <AveRooms> <AveBedrms> "
            "<Population> <AveOccup> <Latitude> <Longitude>"
        )
        sys.exit(1)

    keys = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude"
    ]

    values = [float(v) for v in sys.argv[1:]]
    sample = dict(zip(keys, values))

    model = load_model()
    price = predict(sample, model)

    print(f"Predicted house price (in $100,000 units): {price:.3f}")


if __name__ == "__main__":
    main()
