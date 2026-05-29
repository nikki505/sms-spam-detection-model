import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_dataset():
    data = pd.read_csv("data/spam.csv", encoding="latin-1")

    if "v1" in data.columns and "v2" in data.columns:
        data = data[["v1", "v2"]]
        data.columns = ["label", "message"]

    return data


def train_model(data):
    x = data["message"]
    y = data["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42
    )

    vectorizer = CountVectorizer()
    x_train_vectorized = vectorizer.fit_transform(x_train)
    x_test_vectorized = vectorizer.transform(x_test)

    model = MultinomialNB()
    model.fit(x_train_vectorized, y_train)

    predictions = model.predict(x_test_vectorized)

    print("Model Accuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, predictions))

    return model, vectorizer


def predict_message(model, vectorizer, message):
    message_vectorized = vectorizer.transform([message])
    prediction = model.predict(message_vectorized)

    return prediction[0]


if __name__ == "__main__":
    dataset = load_dataset()
    model, vectorizer = train_model(dataset)

    print("\n--- Test Predictions ---")

    test_messages = [
        "Congratulations! You have won a free iPhone. Click here to claim now.",
        "Hey, are we still meeting for lunch today?",
        "URGENT! Your account has been suspended. Verify your details immediately."
    ]

    for msg in test_messages:
        result = predict_message(model, vectorizer, msg)
        print(f"\nMessage: {msg}")
        print(f"Prediction: {result}")