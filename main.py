import os
import sqlite3
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

from flask import Flask, render_template_string, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

# Try XGBoost (better accuracy)
try:
    from xgboost import XGBClassifier
    USE_XGB = True
except:
    USE_XGB = False

# -------------------- Flask App --------------------
app = Flask(__name__)
app.secret_key = "churn_secret_key"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///churn.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# -------------------- User Model --------------------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    business_name = db.Column(db.String(100))
    email = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# -------------------- Train ML Model --------------------
def train_model():
    # Sample churn dataset (Telco-like)
    data = {
        "tenure": np.random.randint(1, 60, 500),
        "monthly_charges": np.random.randint(50, 120, 500),
        "total_charges": np.random.randint(100, 8000, 500),
        "contract": np.random.randint(0, 3, 500),
        "payment_method": np.random.randint(0, 4, 500),
        "churn": np.random.randint(0, 2, 500)
    }

    df = pd.DataFrame(data)

    X = df.drop("churn", axis=1)
    y = df["churn"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    if USE_XGB:
        model = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            eval_metric='logloss'
        )
    else:
        model = RandomForestClassifier(n_estimators=200)

    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print("Model Accuracy:", acc)

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")

    explainer = shap.Explainer(model, X_train)
    shap_values = explainer(X_test[:1])
    shap.plots.waterfall(shap_values[0], show=False)
    plt.savefig("static/shap.png")
    plt.close()

# -------------------- Routes --------------------
@app.route("/")
def index():
    return redirect(url_for("login"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        user = User(
            business_name=request.form["business"],
            email=request.form["email"],
            password=generate_password_hash(request.form["password"])
        )
        db.session.add(user)
        db.session.commit()
        flash("Registration Successful")
        return redirect(url_for("login"))

    return render_template_string(TEMPLATE_REGISTER)

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(email=request.form["email"]).first()
        if user and check_password_hash(user.password, request.form["password"]):
            login_user(user)
            return redirect(url_for("dashboard"))
        flash("Invalid Credentials")
    return render_template_string(TEMPLATE_LOGIN)

@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    prediction = None
    if request.method == "POST":
        data = [
            float(request.form["tenure"]),
            float(request.form["monthly"]),
            float(request.form["total"]),
            int(request.form["contract"]),
            int(request.form["payment"])
        ]

        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")

        scaled = scaler.transform([data])
        result = model.predict(scaled)[0]

        prediction = "Customer WILL CHURN ❌" if result == 1 else "Customer WILL STAY ✅"

    return render_template_string(TEMPLATE_DASHBOARD, prediction=prediction)

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

# -------------------- HTML Templates --------------------
TEMPLATE_LOGIN = """
<!doctype html>
<html>
<head>
<title>Login</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="container mt-5">
<h3>Business Login</h3>
<form method="post">
<input class="form-control mb-2" name="email" placeholder="Email">
<input class="form-control mb-2" type="password" name="password" placeholder="Password">
<button class="btn btn-primary w-100">Login</button>
<a href="/register">Register</a>
</form>
</body>
</html>
"""

TEMPLATE_REGISTER = """
<!doctype html>
<html>
<head>
<title>Register</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="container mt-5">
<h3>Business Registration</h3>
<form method="post">
<input class="form-control mb-2" name="business" placeholder="Business Name">
<input class="form-control mb-2" name="email" placeholder="Email">
<input class="form-control mb-2" type="password" name="password" placeholder="Password">
<button class="btn btn-success w-100">Register</button>
</form>
</body>
</html>
"""

TEMPLATE_DASHBOARD = """
<!doctype html>
<html>
<head>
<title>Churn Dashboard</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="container mt-4">
<h3>Welcome {{ current_user.business_name }}</h3>

<form method="post" class="row g-2">
<input class="form-control col" name="tenure" placeholder="Tenure (months)">
<input class="form-control col" name="monthly" placeholder="Monthly Charges">
<input class="form-control col" name="total" placeholder="Total Charges">
<select class="form-control col" name="contract">
<option value="0">Month-to-month</option>
<option value="1">One year</option>
<option value="2">Two year</option>
</select>
<select class="form-control col" name="payment">
<option value="0">Credit Card</option>
<option value="1">Debit Card</option>
<option value="2">UPI</option>
<option value="3">Cash</option>
</select>
<button class="btn btn-primary">Predict</button>
</form>

{% if prediction %}
<h4 class="mt-3">{{ prediction }}</h4>
<img src="/static/shap.png" class="img-fluid mt-3">
{% endif %}

<a href="/logout">Logout</a>
</body>
</html>
"""

# -------------------- Main --------------------
if __name__ == "__main__":
    if not os.path.exists("churn.db"):
        db.create_all()
        train_model()

    os.makedirs("static", exist_ok=True)
    app.run(debug=True)
