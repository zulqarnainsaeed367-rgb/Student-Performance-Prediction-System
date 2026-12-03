"""
app.py – Flask prediction server and frontend
Serves sequence-model predictions and pre-computed analysis endpoints.

FIXED:
  - All paths resolved relative to this file's directory so the app works
    regardless of the working directory from which it is launched.
  - Missing preprocessors are rebuilt from the included studentInfo.csv.
  - /health reports detailed load status.
  - CORS header added so browser-based frontends can call the API.
"""

import os
import sys
import pickle
import logging
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, make_response, send_from_directory
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ── Resolve project root relative to this file ────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
PREPROC_DIR = os.path.join(BASE_DIR, "preprocessors")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOT_DIR    = os.path.join(BASE_DIR, "plots")
MODEL_NAMES = ["LSTM", "Bi-LSTM", "GRU", "CNN-LSTM"]
_models_in_model_dir = any(
    os.path.isfile(os.path.join(MODEL_DIR, f"{name}.keras")) for name in MODEL_NAMES
)
_models_in_project_root = any(
    os.path.isfile(os.path.join(BASE_DIR, f"{name}.keras")) for name in MODEL_NAMES
)
if not _models_in_model_dir and _models_in_project_root:
    MODEL_DIR = BASE_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,    exist_ok=True)

app = Flask(__name__)

# ── CORS helper ───────────────────────────────────────────────────────────────
def _add_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

@app.after_request
def after_request(response):
    return _add_cors(response)

@app.route("/", defaults={"path": ""}, methods=["OPTIONS"])
@app.route("/<path:path>",             methods=["OPTIONS"])
def options_handler(path):
    return _add_cors(make_response("", 204))

@app.route("/", methods=["GET"])
def index():
    return send_from_directory(BASE_DIR, "main.html")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load preprocessors
# ─────────────────────────────────────────────────────────────────────────────
LOAD_ERRORS = []

label_encoders      = None
demo_scaler         = None
MAX_SEQ_LEN         = None
n_features          = None

print(f"[app.py] BASE_DIR = {BASE_DIR}")
print("Loading preprocessors…")

_preproc_files = {
    "label_encoders.pkl":     "label_encoders",
    "demo_scaler.pkl":        "demo_scaler",
}

_loaded = {}
for fname, key in _preproc_files.items():
    fpath = os.path.join(PREPROC_DIR, fname)
    if not os.path.exists(fpath):
        msg = f"Missing: {fpath}"
        print(f"  ⚠️  {msg} (will rebuild from studentInfo.csv when possible)")
    else:
        try:
            with open(fpath, "rb") as f:
                _loaded[key] = pickle.load(f)
            print(f"  ✅ {fname}")
        except Exception as e:
            msg = f"Load error {fname}: {e}"
            LOAD_ERRORS.append(msg)
            print(f"  ❌ {msg}")

if "label_encoders"      in _loaded: label_encoders      = _loaded["label_encoders"]
if "demo_scaler"         in _loaded: demo_scaler         = _loaded["demo_scaler"]

_CAT_COLS = ['gender', 'region', 'highest_education', 'imd_band', 'age_band', 'disability']
_NUM_COLS = ['num_of_prev_attempts', 'studied_credits']

if label_encoders is None or demo_scaler is None:
    student_info_path = os.path.join(BASE_DIR, "studentInfo.csv")
    if os.path.isfile(student_info_path):
        try:
            student_info = pd.read_csv(student_info_path)
            if label_encoders is None:
                label_encoders = {}
                for col in _CAT_COLS:
                    values = student_info[col].fillna(student_info[col].mode().iloc[0]).astype(str)
                    encoder = LabelEncoder()
                    encoder.fit(values)
                    label_encoders[col] = encoder
            if demo_scaler is None:
                train_rows = student_info[
                    student_info["final_result"].isin(["Pass", "Distinction", "Fail", "Withdrawn"])
                ]
                numeric_values = train_rows[_NUM_COLS].apply(pd.to_numeric, errors="coerce")
                demo_scaler = StandardScaler().fit(numeric_values.dropna())
            print("  ✅ Rebuilt missing categorical encoders and demographics scaler from studentInfo.csv")
            os.makedirs(PREPROC_DIR, exist_ok=True)
            for fname, key, value in [
                ("label_encoders.pkl", "label_encoders", label_encoders),
                ("demo_scaler.pkl", "demo_scaler", demo_scaler),
            ]:
                if key not in _loaded:
                    try:
                        with open(os.path.join(PREPROC_DIR, fname), "wb") as f:
                            pickle.dump(value, f)
                        print(f"  ✅ Saved {fname}")
                    except OSError as e:
                        msg = f"Could not save {fname}: {e}"
                        LOAD_ERRORS.append(msg)
                        print(f"  ⚠️  {msg}")
        except Exception as e:
            LOAD_ERRORS.append(f"Could not rebuild preprocessors from studentInfo.csv: {e}")
            print(f"  ❌ {LOAD_ERRORS[-1]}")

preprocessors_ok = label_encoders is not None and demo_scaler is not None
print("✅ Preprocessors ready." if preprocessors_ok else "⚠️  Preprocessors incomplete — /predict may fail.")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Load models
# ─────────────────────────────────────────────────────────────────────────────
MODELS = {}

print("Loading models…")
# Load the included Keras 2 models using the matching legacy Keras API.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_USE_LEGACY_KERAS"] = "1"
logging.getLogger("tensorflow").setLevel(logging.ERROR)
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    TF_OK = True
except ImportError as e:
    LOAD_ERRORS.append(f"TensorFlow import failed: {e}")
    print(f"  ❌ TensorFlow not available: {e}")
    TF_OK = False

if TF_OK:
    for name in MODEL_NAMES:
        path = os.path.join(MODEL_DIR, f"{name}.keras")
        if not os.path.exists(path):
            print(f"  ⚠️  {name}.keras not found at {path}")
        else:
            try:
                model = tf.keras.models.load_model(path, compile=False)
                input_shape = model.input_shape
                if isinstance(input_shape, list):
                    raise ValueError("Expected a single sequence input")
                model_seq_len, model_features = input_shape[1:3]
                if model_seq_len is None or model_features is None:
                    raise ValueError(f"Model input shape must be fixed, got {input_shape}")
                if MAX_SEQ_LEN is None:
                    MAX_SEQ_LEN = int(model_seq_len)
                    n_features = int(model_features)
                elif MAX_SEQ_LEN != model_seq_len or n_features != model_features:
                    raise ValueError(f"Model input shape differs from loaded models: {input_shape}")
                MODELS[name] = model
                print(f"  ✅ {name}")
            except Exception as e:
                msg = f"Model load error {name}: {e}"
                LOAD_ERRORS.append(msg)
                print(f"  ❌ {msg}")

print(f"Models loaded: {list(MODELS.keys()) or 'none'}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Preprocessing helper
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_sequence(data: dict) -> np.ndarray:
    """
    Convert profile and daily activity data to the training sequence shape.
    Raises RuntimeError if preprocessors are not loaded.
    """
    if not preprocessors_ok or MAX_SEQ_LEN is None or n_features is None:
        raise RuntimeError(
            "Preprocessors or model input dimensions are unavailable. Ensure studentInfo.csv "
            "or the preprocessors/ artifacts exist next to app.py."
        )

    if n_features < 3 + len(_CAT_COLS) + len(_NUM_COLS):
        raise RuntimeError(f"Model expects {n_features} features; the sequence requires 11.")

    daily_data = data.get("daily_data")
    if not isinstance(daily_data, list):
        raise ValueError("'daily_data' must be a list of daily activity records.")
    if any(not isinstance(entry, dict) for entry in daily_data):
        raise ValueError("Each daily_data entry must be an object.")
    if not daily_data or all(
        float(entry.get("sum_click") or 0) == 0
        and float(entry.get("activity_count") or 0) == 0
        and entry.get("score") in (None, "")
        for entry in daily_data
    ):
        daily_data = [{
            "day": 0,
            "sum_click": data.get("total_clicks", 0),
            "activity_count": 0,
            "score": data.get("avg_score", 0),
        }]

    daily_by_day = {}
    for entry in daily_data:
        day = int(entry.get("day", 0))
        score = entry.get("score")
        previous = daily_by_day.get(day, (0.0, 0.0, None))
        daily_by_day[day] = (
            previous[0] + float(entry.get("sum_click") or 0),
            previous[1] + float(entry.get("activity_count") or 0),
            previous[2] if score in (None, "") else float(score),
        )

    X = np.zeros((1, MAX_SEQ_LEN, n_features), dtype=np.float32)
    sequence_length = 0
    if daily_by_day:
        first_day = min(daily_by_day)
        last_day = min(max(daily_by_day), first_day + MAX_SEQ_LEN - 1)
        sequence_length = last_day - first_day + 1
        last_score = 0.0
        for index, day in enumerate(range(first_day, last_day + 1)):
            clicks, activities, score = daily_by_day.get(day, (0.0, 0.0, None))
            if score is not None:
                last_score = score
            X[0, index, :3] = [clicks, activities, last_score]

    demo_values = []
    for col in _CAT_COLS:
        val = str(data.get(col, ""))
        le  = label_encoders.get(col)
        if le is not None:
            known = set(le.classes_)
            val   = val if val in known else le.classes_[0]
            demo_values.append(float(le.transform([val])[0]))
        else:
            demo_values.append(0.0)

    numeric_values = [[float(data.get(col, 0)) for col in _NUM_COLS]]
    demo_values.extend(demo_scaler.transform(numeric_values)[0].tolist())
    X[0, :sequence_length, 3:3 + len(demo_values)] = demo_values

    return X

# ─────────────────────────────────────────────────────────────────────────────
# 4. /predict  (POST)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body (JSON):
      {
        "model": "LSTM" | "Bi-LSTM" | "GRU" | "CNN-LSTM",
        "gender": "M",
        "region": "South East Region",
        "highest_education": "A Level or Equivalent",
        "imd_band": "50-60%",
        "age_band": "35-55",
        "disability": "N",
        "num_of_prev_attempts": 0,
        "studied_credits": 60,
        "avg_score": 72.5,
        "submission_count": 5,
        "total_clicks": 3400,
        "active_days": 120,
        "engagement_ratio": 28.3
      }
    Returns:
      { "model": str, "prediction": 0|1, "probability": float, "label": str }
    """
    try:
        payload = request.get_json(force=True, silent=True) or {}
        data = payload.get("data", payload)
        if not isinstance(data, dict):
            return jsonify({"error": "'data' must be an object."}), 400
        model_name = str(payload.get("model", data.get("model", "LSTM")))

        if not MODELS:
            return jsonify({
                "error": "No models are loaded. Ensure models/ directory exists with .keras files.",
                "load_errors": LOAD_ERRORS,
            }), 503

        if model_name not in MODELS:
            return jsonify({
                "error": f"Model '{model_name}' not available.",
                "available": list(MODELS.keys()),
            }), 400

        mdl = MODELS[model_name]
        X = preprocess_sequence(data)

        prob = float(mdl.predict(X, verbose=0)[0][0])
        pred = int(prob > 0.5)

        return jsonify({
            "model":       model_name,
            "prediction":  pred,
            "probability": round(prob, 4),
            "label":       "Pass/Distinction" if pred == 1 else "Fail/Withdrawn",
        })

    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    except (TypeError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ─────────────────────────────────────────────────────────────────────────────
# 5. /shap  (GET)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/shap", methods=["GET"])
def shap_endpoint():
    """
    GET /shap
    Returns pre-computed SHAP results (top features + image paths).
    Run shap_analysis.py first to generate these files.
    """
    fi_path      = os.path.join(RESULTS_DIR, "gru_feature_importance.csv")
    summary_img  = os.path.join(PLOT_DIR,    "gru_shap_summary.png")
    bar_img      = os.path.join(PLOT_DIR,    "gru_shap_bar.png")
    shap_npy     = os.path.join(RESULTS_DIR, "gru_shap_values.npy")

    errors        = []
    top_features  = []

    # Load feature importance CSV
    if os.path.exists(fi_path):
        try:
            fi_df = pd.read_csv(fi_path)
            top_features = [
                {
                    "rank":          int(i + 1),
                    "feature":       str(row["feature"]),
                    "mean_abs_shap": round(float(row["mean_abs_shap"]), 6),
                }
                for i, row in fi_df.head(10).iterrows()
            ]
        except Exception as e:
            errors.append(f"Could not read {fi_path}: {e}")
    else:
        errors.append(f"Feature importance CSV not found: {fi_path} — run shap_analysis.py first.")

    # Verify assets
    for label, path in [("summary_plot", summary_img), ("bar_plot", bar_img),
                         ("shap_values_npy", shap_npy)]:
        if not os.path.exists(path):
            errors.append(f"{label} not found: {path}")

    return jsonify({
        "model":          "GRU",
        "explainer_note": "Computed by shap_analysis.py (DeepExplainer → GradientExplainer → KernelExplainer fallback)",
        "top_features":   top_features,
        "files": {
            "summary_plot":    summary_img,
            "bar_plot":        bar_img,
            "importance_csv":  fi_path,
            "shap_values_npy": shap_npy,
        },
        "errors": errors,
        "ready":  len(errors) == 0,
    })

# ─────────────────────────────────────────────────────────────────────────────
# 6. /fairness  (GET)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/fairness", methods=["GET"])
def fairness_endpoint():
    """
    GET /fairness
    Returns pre-computed fairness metrics and chart paths.
    Run fairness_analysis.py first to generate these files.
    """
    ATTRS = ["gender", "region", "disability"]

    errors          = []
    fairness_metrics = {}
    group_details   = {}
    charts          = {}

    # Summary CSV
    summary_path = os.path.join(RESULTS_DIR, "fairness_summary.csv")
    if os.path.exists(summary_path):
        try:
            sdf = pd.read_csv(summary_path)
            for _, row in sdf.iterrows():
                attr = str(row.get("sensitive_attribute", "unknown"))
                di   = row.get("disparate_impact_ratio", float("nan"))
                fairness_metrics[attr] = {
                    "demographic_parity_difference": float(row.get("demographic_parity_difference", float("nan"))),
                    "equal_opportunity_difference":  float(row.get("equal_opportunity_difference",  float("nan"))),
                    "disparate_impact_ratio":        float(di),
                    "n_groups":                      int(row.get("n_groups", 0)),
                    "adverse_impact_flag":           (float(di) < 0.8) if not pd.isna(di) else False,
                }
        except Exception as e:
            errors.append(f"Could not read fairness_summary.csv: {e}")
    else:
        errors.append(f"fairness_summary.csv not found: {summary_path} — run fairness_analysis.py first.")

    # Per-attribute details
    for attr in ATTRS:
        chart = os.path.join(PLOT_DIR,    f"fairness_{attr}.png")
        csv   = os.path.join(RESULTS_DIR, f"fairness_{attr}.csv")
        charts[attr] = chart

        if not os.path.exists(chart):
            errors.append(f"Chart not found: {chart}")

        if os.path.exists(csv):
            try:
                gdf = pd.read_csv(csv)
                group_details[attr] = gdf.to_dict(orient="records")
            except Exception as e:
                errors.append(f"Could not read {csv}: {e}")
        else:
            errors.append(f"Group CSV not found: {csv}")

    return jsonify({
        "model":           "GRU",
        "fairness_metrics": fairness_metrics,
        "group_details":    group_details,
        "charts":           charts,
        "errors":           errors,
        "ready":            len(errors) == 0,
    })

# ─────────────────────────────────────────────────────────────────────────────
# 7. /health  (GET)
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":            "ok",
        "base_dir":          BASE_DIR,
        "models_loaded":     list(MODELS.keys()),
        "preprocessors_ok":  preprocessors_ok,
        "shap_ready":        os.path.exists(os.path.join(RESULTS_DIR, "gru_feature_importance.csv")),
        "fairness_ready":    os.path.exists(os.path.join(RESULTS_DIR, "fairness_summary.csv")),
        "startup_errors":    LOAD_ERRORS,
    })

# ─────────────────────────────────────────────────────────────────────────────
# 8. /models  (GET) – convenience list
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/models", methods=["GET"])
def list_models():
    return jsonify({
        "available": list(MODELS.keys()),
        "expected":  MODEL_NAMES,
    })

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀 Flask app starting on http://0.0.0.0:{port}")
    print(f"   BASE_DIR : {BASE_DIR}")
    print(f"   Endpoints: GET /  GET /health  GET /models  GET /shap  GET /fairness")
    print(f"              POST /predict")
    app.run(host="0.0.0.0", port=port, debug=False)