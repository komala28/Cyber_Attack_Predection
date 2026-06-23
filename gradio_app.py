import os
import re
import joblib
import pandas as pd
import gradio as gr

MODEL_PATH = "cyber_attack_model.joblib"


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


def infer_possible_attacker(sender_name: str, receiver_name: str, attack_label: str) -> str:
    if attack_label == "No Attack":
        return "No attacker detected"
    return f"Possible interceptor between {sender_name} and {receiver_name}"


def infer_target(receiver_name: str, attack_label: str) -> str:
    if attack_label == "No Attack":
        return f"{receiver_name} (safe communication)"
    return receiver_name


def infer_severity(attack_label: str) -> str:
    severity_map = {
        "No Attack": "Low",
        "Message Tampering": "Medium",
        "Malicious Link Injection": "High",
        "Phishing": "High",
        "Credential Theft": "Critical",
        "Business Email Compromise": "Critical",
    }
    return severity_map.get(attack_label, "Unknown")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found. First run train.py"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict"):
        raise ValueError("Loaded object is not a valid trained model.")

    return model


model = load_model()


def predict_attack(sender_name, receiver_name, sender_message, receiver_message, channel, location):
    sender_name = str(sender_name).strip()
    receiver_name = str(receiver_name).strip()
    sender_message = str(sender_message).strip()
    receiver_message = str(receiver_message).strip()
    channel = str(channel).strip()
    location = str(location).strip()

    if not sender_name:
        raise ValueError("Sender name is required.")
    if not receiver_name:
        raise ValueError("Receiver name is required.")
    if not sender_message:
        raise ValueError("Sender message is required.")
    if not receiver_message:
        raise ValueError("Receiver message is required.")
    if not channel:
        raise ValueError("Channel is required.")
    if not location:
        raise ValueError("Location is required.")

    row = pd.DataFrame([
        {
            "channel": channel,
            "location": location,
            "sender_message": sender_message,
            "receiver_message": receiver_message,
        }
    ])

    row = create_features(row)

    X_row = row[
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

    attack_label = model.predict(X_row)[0]
    possible_attacker = infer_possible_attacker(sender_name, receiver_name, attack_label)
    target = infer_target(receiver_name, attack_label)
    severity = infer_severity(attack_label)
    where_text = f"{channel} channel at {location}"

    full_analysis = (
        f"Prediction: {attack_label}\n"
        f"Severity: {severity}\n"
        f"Possible Attacker: {possible_attacker}\n"
        f"Target: {target}\n"
        f"Where: {where_text}"
    )

    return (
        full_analysis,
        attack_label,
        severity,
        possible_attacker,
        target,
        where_text
    )


def safe_predict(sender_name, receiver_name, sender_message, receiver_message, channel, location):
    try:
        return predict_attack(
            sender_name,
            receiver_name,
            sender_message,
            receiver_message,
            channel,
            location
        )
    except Exception as e:
        msg = f"Error: {str(e)}"
        return msg, msg, msg, msg, msg, msg


with gr.Blocks(title="Cyber Attack Prediction System") as demo:
    gr.Markdown(
        """
# Cyber Attack Prediction System

Enter sender and receiver communication details.  
The trained model predicts whether the communication is safe or which cyber attack occurred.
"""
    )

    with gr.Row():
        with gr.Column():
            sender_name = gr.Textbox(label="Sender Name", placeholder="Enter sender name")
            receiver_name = gr.Textbox(label="Receiver Name", placeholder="Enter receiver name")
            sender_message = gr.Textbox(label="Sender Message", lines=4, placeholder="Enter sender message")
            receiver_message = gr.Textbox(label="Receiver Message", lines=4, placeholder="Enter receiver message")
            channel = gr.Dropdown(
                choices=["SMS", "Email", "WhatsApp", "UPI", "Telegram", "Other"],
                label="Channel",
                value="Email"
            )
            location = gr.Textbox(label="Location", placeholder="Enter location")
            predict_btn = gr.Button("Predict")
            clear_btn = gr.Button("Clear")

        with gr.Column():
            full_analysis = gr.Textbox(label="Full Analysis", lines=8)
            prediction = gr.Textbox(label="Prediction")
            severity = gr.Textbox(label="Severity")
            possible_attacker = gr.Textbox(label="Possible Attacker")
            target = gr.Textbox(label="Target")
            where_box = gr.Textbox(label="Where")

    predict_btn.click(
        fn=safe_predict,
        inputs=[sender_name, receiver_name, sender_message, receiver_message, channel, location],
        outputs=[full_analysis, prediction, severity, possible_attacker, target, where_box]
    )

    clear_btn.click(
        fn=lambda: ("", "", "", "", "Email", "", "", "", "", "", "", ""),
        inputs=[],
        outputs=[
            sender_name,
            receiver_name,
            sender_message,
            receiver_message,
            channel,
            location,
            full_analysis,
            prediction,
            severity,
            possible_attacker,
            target,
            where_box,
        ],
    )

if __name__ == "__main__":
    demo.launch()