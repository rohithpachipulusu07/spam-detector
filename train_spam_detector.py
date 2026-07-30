from pathlib import Path
import argparse
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).with_name("spam.csv")
MODEL_PATH = Path(__file__).with_name("spam_detector_model.joblib")


def load_dataset(path: Path):
    df = pd.read_csv(path, encoding="latin-1", usecols=[0, 1], header=0)
    df.columns = ["label", "message"]
    df = df.dropna(subset=["message"])
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]

    messages = df["message"].astype(str).tolist()
    labels = (df["label"] == "spam").astype(int).tolist()
    return messages, labels


def train_model(messages, labels, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        messages,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=3000, solver="liblinear")
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=["ham", "spam"],
        zero_division=0,
    )

    return vectorizer, model, accuracy, report


def save_model(vectorizer, model, output_path: Path):
    joblib.dump({"vectorizer": vectorizer, "model": model}, output_path)


def predict_message(text: str, vectorizer, model):
    transformed = vectorizer.transform([text])
    prediction = model.predict(transformed)[0]
    return "spam" if prediction == 1 else "ham"


def main():
    parser = argparse.ArgumentParser(description="Train a spam detector from the SMS dataset")
    parser.add_argument("--predict", help="Optional message to classify after training")
    args = parser.parse_args()

    messages, labels = load_dataset(DATA_PATH)
    vectorizer, model, accuracy, report = train_model(messages, labels)

    save_model(vectorizer, model, MODEL_PATH)

    print(f"Training completed. Test accuracy: {accuracy:.3f}")
    print("Classification report:")
    print(report)
    print(f"Model saved to {MODEL_PATH}")

    if args.predict:
        result = predict_message(args.predict, vectorizer, model)
        print(f"Prediction for '{args.predict}': {result}")


if __name__ == "__main__":
    main()
