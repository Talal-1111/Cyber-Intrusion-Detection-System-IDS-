from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
import os

from ids_project import (
    MODEL_PATH,
    ENCODERS_PATH,
    NORMAL_VALUE_PATH,
    train_and_save,
)

app = Flask(__name__)

model = None
encoders = None
normal_value = None


def load_artifacts():
    global model, encoders, normal_value

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        print("⚠ No model found. Training...")
        train_and_save()

    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    normal_value = joblib.load(NORMAL_VALUE_PATH)

    print("✅ Model + encoders loaded.")


load_artifacts()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict_raw", methods=["POST"])
def predict_raw():
    data = request.get_json(silent=True)
    if not data or "row" not in data:
        return jsonify({"error": "Missing 'row'"}), 400

    row = data["row"]
    if len(row) != 41:
        return jsonify({"error": f"Expected 41 values, got {len(row)}"}), 400

    encoded = []

    for i, value in enumerate(row):
        col_name = f"f{i}"

        if col_name in encoders:
            le = encoders[col_name]
            try:
                val = le.transform([str(value)])[0]
            except:
                val = le.transform([le.classes_[0]])[0]
            encoded.append(val)
        else:
            encoded.append(float(value))

    X = np.array(encoded).reshape(1, -1)
    pred = int(model.predict(X)[0])

    return jsonify({
        "prediction": pred,
        "label": "normal" if pred == 1 else "attack"
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
