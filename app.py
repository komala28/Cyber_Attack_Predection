import os
import re
import sqlite3
import joblib
import pandas as pd
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session, g
)
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Use /tmp for database on Vercel (serverless), otherwise use local directory
if os.environ.get('VERCEL'):
    DB_PATH = "/tmp/app.db"
else:
    DB_PATH = os.path.join(BASE_DIR, "app.db")

DB_DIR = os.path.dirname(DB_PATH)
os.makedirs(DB_DIR, exist_ok=True)

MODEL_PATH = os.path.join(BASE_DIR, "cyber_attack_model.joblib")

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-secret-key"


# -----------------------------
# Database helpers
# -----------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()

    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            phone TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            sender_name TEXT NOT NULL,
            receiver_name TEXT NOT NULL,
            sender_message TEXT NOT NULL,
            receiver_message TEXT NOT NULL,
            channel TEXT NOT NULL,
            location TEXT NOT NULL,
            prediction TEXT NOT NULL,
            severity TEXT NOT NULL,
            possible_attacker TEXT NOT NULL,
            target TEXT NOT NULL,
            where_text TEXT NOT NULL,
            full_analysis TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    db.commit()


# -----------------------------
# Auth decorator
# -----------------------------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function


# -----------------------------
# Model / prediction helpers
# -----------------------------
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
            f"Model file '{MODEL_PATH}' not found. Please ensure cyber_attack_model.joblib exists in the project root."
        )

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        raise ValueError(f"Failed to load model: {str(e)}")

    if not hasattr(model, "predict"):
        raise ValueError("Loaded object is not a valid trained model.")

    return model


def predict_attack(model, sender_name, receiver_name, sender_message, receiver_message, channel, location):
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
    # 🤖 Step 1: Model prediction
    attack_label = model.predict(X_row)[0]

# 🧠 Step 2: Custom rule-based logic (ADD HERE)
    sender_clean = str(sender_message).strip().lower()
    receiver_clean = str(receiver_message).strip().lower()

# 🔴 Define keywords
    otp_words = ["otp", "pin"]
    link_words = ["http", "www", ".com", ".in", ".org"]
    payment_words = ["payment", "transfer", "bank", "upi", "money"]
    phishing_words = ["password", "reset"]

# ✅ Step 1: Detect specific attacks FIRST
    if sender_clean==receiver_clean:
        attack_label="No Attack"
    else:
        if any(word in receiver_clean for word in otp_words):
            attack_label = "Credential Theft"

        elif any(word in receiver_clean for word in link_words):
            attack_label = "Malicious Link Injection"

        elif any(word in receiver_clean for word in payment_words):
            attack_label = "Business Email Compromise"

        elif any(word in receiver_clean for word in phishing_words):
            attack_label = "Phishing"

# ✅ Step 2: If message changed → Message Tampering
        elif sender_clean != receiver_clean:
            attack_label = "Message Tampering"


# 📊 Step 3: Continue normal processing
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

    return {
        "prediction": attack_label,
        "severity": severity,
        "possible_attacker": possible_attacker,
        "target": target,
        "where_text": where_text,
        "full_analysis": full_analysis
    }


# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        if not full_name or not email or not phone or not password or not confirm_password:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")

        db = get_db()
        existing_user = db.execute(
            "SELECT * FROM users WHERE email = ? OR phone = ?",
            (email, phone)
        ).fetchone()

        if existing_user:
            flash("Email or phone already registered.", "danger")
            return render_template("register.html")

        hashed_password = generate_password_hash(password)

        db.execute(
            "INSERT INTO users (full_name, email, phone, password, created_at) VALUES (?, ?, ?, ?, ?)",
            (full_name, email, phone, hashed_password, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        db.commit()

        flash("Registration successful. Please login.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email_or_phone = request.form.get("email_or_phone", "").strip().lower()
        password = request.form.get("password", "").strip()

        if not email_or_phone or not password:
            flash("Both fields are required.", "danger")
            return render_template("login.html")

        db = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE email = ? OR phone = ?",
            (email_or_phone, email_or_phone)
        ).fetchone()

        if user and check_password_hash(user["password"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            flash("Login successful.", "success")
            return redirect(url_for("dashboard"))

        flash("Invalid credentials.", "danger")
        return render_template("login.html")

    return render_template("login.html")


@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    result = None
    form_data = {
        "sender_name": "",
        "receiver_name": "",
        "sender_message": "",
        "receiver_message": "",
        "channel": "Email",
        "location": ""
    }

    if request.method == "POST":
        try:
            form_data["sender_name"] = request.form.get("sender_name", "").strip()
            form_data["receiver_name"] = request.form.get("receiver_name", "").strip()
            form_data["sender_message"] = request.form.get("sender_message", "").strip()
            form_data["receiver_message"] = request.form.get("receiver_message", "").strip()
            form_data["channel"] = request.form.get("channel", "").strip()
            form_data["location"] = request.form.get("location", "").strip()

            if not all(form_data.values()):
                flash("All fields are required.", "danger")
                return render_template("dashboard.html", result=result, form_data=form_data)

            model = load_model()
            result = predict_attack(
                model=model,
                sender_name=form_data["sender_name"],
                receiver_name=form_data["receiver_name"],
                sender_message=form_data["sender_message"],
                receiver_message=form_data["receiver_message"],
                channel=form_data["channel"],
                location=form_data["location"]
            )

            db = get_db()
            db.execute("""
                INSERT INTO predictions (
                    user_id, sender_name, receiver_name, sender_message, receiver_message,
                    channel, location, prediction, severity, possible_attacker,
                    target, where_text, full_analysis, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session["user_id"],
                form_data["sender_name"],
                form_data["receiver_name"],
                form_data["sender_message"],
                form_data["receiver_message"],
                form_data["channel"],
                form_data["location"],
                result["prediction"],
                result["severity"],
                result["possible_attacker"],
                result["target"],
                result["where_text"],
                result["full_analysis"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))
            db.commit()

            flash("Prediction completed successfully.", "success")

        except FileNotFoundError as e:
            flash(f"Model error: {str(e)}", "danger")
        except ValueError as e:
            flash(f"Prediction failed: {str(e)}", "danger")
        except Exception as e:
            flash(f"Error: {str(e)}", "danger")
            import traceback
            traceback.print_exc()

    return render_template("dashboard.html", result=result, form_data=form_data)


@app.route("/history")
@login_required
def history():
    db = get_db()
    rows = db.execute("""
        SELECT * FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()
    return render_template("history.html", rows=rows)


@app.route("/clear", methods=["POST"])
@login_required
def clear_history():
    db = get_db()
    db.execute("DELETE FROM predictions WHERE user_id = ?", (session["user_id"],))
    db.commit()
    flash("History cleared successfully.", "info")
    return redirect(url_for("history"))


@app.route("/logout")
@login_required
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("login"))


with app.app_context():
    init_db()

if __name__ == "__main__":
    app.run(debug=True) 