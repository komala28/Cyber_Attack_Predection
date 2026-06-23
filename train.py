import os
import re
import math
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


MODEL_PATH = "cyber_attack_model.joblib"
DATASET_PATH = "cyber_attack_dataset.csv"


def normalize_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def contains_url(text: str) -> int:
    text = normalize_text(text)
    pattern = r"(http[s]?://|www\.|[a-zA-Z0-9-]+\.(com|in|org|net|io|co))"
    return 1 if re.search(pattern, text) else 0


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in ["sender_message", "receiver_message", "channel", "location"]:
        df[col] = df[col].fillna("").astype(str)

    df["sender_message_norm"] = df["sender_message"].apply(normalize_text)
    df["receiver_message_norm"] = df["receiver_message"].apply(normalize_text)

    df["same_message"] = (
        df["sender_message_norm"] == df["receiver_message_norm"]
    ).astype(int)

    df["sender_len"] = df["sender_message_norm"].apply(len)
    df["receiver_len"] = df["receiver_message_norm"].apply(len)
    df["length_diff"] = (df["sender_len"] - df["receiver_len"]).abs()

    df["url_in_sender"] = df["sender_message_norm"].apply(contains_url)
    df["url_in_receiver"] = df["receiver_message_norm"].apply(contains_url)

    sensitive_words = ["otp", "password", "pin"]
    finance_words = ["money", "transfer", "bank", "payment", "upi"]
    urgent_words = ["urgent", "immediately", "now", "asap"]

    df["otp_word"] = df["receiver_message_norm"].apply(
        lambda x: int(any(word in x for word in sensitive_words))
    )
    df["money_word"] = df["receiver_message_norm"].apply(
        lambda x: int(any(word in x for word in finance_words))
    )
    df["urgent_word"] = df["receiver_message_norm"].apply(
        lambda x: int(any(word in x for word in urgent_words))
    )

    return df


def build_demo_dataset():
    data = [
        {"channel": "SMS", "location": "Remote Network", "sender_message": "Do not share OTP with anyone", "receiver_message": "Do not share OTP with anyone", "attack_label": "No Attack"},
        {"channel": "Email", "location": "Office Network", "sender_message": "Meeting at 4 PM", "receiver_message": "Meeting at 4 PM", "attack_label": "No Attack"},
        {"channel": "WhatsApp", "location": "Home", "sender_message": "Payment completed successfully", "receiver_message": "Payment completed successfully", "attack_label": "No Attack"},
        {"channel": "Email", "location": "Branch Office", "sender_message": "Invoice attached", "receiver_message": "Invoice attached", "attack_label": "No Attack"},

        {"channel": "SMS", "location": "Remote Network", "sender_message": "Do not share OTP with anyone", "receiver_message": "Share OTP immediately", "attack_label": "Credential Theft"},
        {"channel": "SMS", "location": "Unknown Node", "sender_message": "Your bank balance is safe", "receiver_message": "Your bank balance is safe send OTP now", "attack_label": "Credential Theft"},

        {"channel": "Email", "location": "Office Network", "sender_message": "Meeting at 4 PM", "receiver_message": "Meeting at 4 PM click www.fakebank.com", "attack_label": "Malicious Link Injection"},
        {"channel": "Telegram", "location": "Public WiFi", "sender_message": "Join the meeting tomorrow", "receiver_message": "Join the meeting tomorrow at www.fake-login.com", "attack_label": "Malicious Link Injection"},

        {"channel": "UPI", "location": "Bank Server", "sender_message": "Do not transfer money now", "receiver_message": "Transfer money now to this account", "attack_label": "Business Email Compromise"},
        {"channel": "Email", "location": "Finance Office", "sender_message": "Do not approve payment", "receiver_message": "Approve payment immediately", "attack_label": "Business Email Compromise"},

        {"channel": "Telegram", "location": "Public WiFi", "sender_message": "Reset password tomorrow", "receiver_message": "Reset password now", "attack_label": "Phishing"},
        {"channel": "Email", "location": "Remote Gateway", "sender_message": "Your password reset is tomorrow", "receiver_message": "Reset password immediately", "attack_label": "Phishing"},

        {"channel": "Email", "location": "Branch Office", "sender_message": "Invoice attached", "receiver_message": "Invoice attached pay immediately", "attack_label": "Message Tampering"},
        {"channel": "SMS", "location": "Remote Node", "sender_message": "Report submitted", "receiver_message": "Report submitted urgently send payment", "attack_label": "Message Tampering"},
    ]
    df = pd.DataFrame(data)
    df.to_csv(DATASET_PATH, index=False)
    return df


def load_dataset():
    if not os.path.exists(DATASET_PATH):
        return build_demo_dataset()
    return pd.read_csv(DATASET_PATH)


def train_model():
    df = load_dataset()
    df = create_features(df)

    X = df[
        [
            "channel",
            "location",
            "sender_message_norm",
            "receiver_message_norm",
            "same_message",
            "sender_len",
            "receiver_len",
            "length_diff",
            "url_in_sender",
            "url_in_receiver",
            "otp_word",
            "money_word",
            "urgent_word",
        ]
    ]
    y = df["attack_label"]

    categorical_features = ["channel", "location"]
    numeric_features = [
        "same_message",
        "sender_len",
        "receiver_len",
        "length_diff",
        "url_in_sender",
        "url_in_receiver",
        "otp_word",
        "money_word",
        "urgent_word",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("sender_text", TfidfVectorizer(), "sender_message_norm"),
            ("receiver_text", TfidfVectorizer(), "receiver_message_norm"),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    class_counts = y.value_counts()
    n_classes = y.nunique()
    n_samples = len(df)
    test_ratio = 0.2
    test_count = math.ceil(n_samples * test_ratio)

    print("Class counts:")
    print(class_counts)
    print()
    print(f"Total samples: {n_samples}")
    print(f"Number of classes: {n_classes}")
    print(f"Planned test samples: {test_count}")
    print()

    can_use_stratify = (
        class_counts.min() >= 2 and
        test_count >= n_classes
    )

    if can_use_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_ratio,
            random_state=42,
            stratify=y
        )
        print("Using stratified train-test split.\n")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_ratio,
            random_state=42
        )
        print("Using non-stratified train-test split.\n")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()