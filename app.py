import os
import time
import logging
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from flask import (
    Flask,
    render_template,
    request,
    flash,
    send_from_directory,
    redirect,
    url_for
)

from werkzeug.utils import secure_filename

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

########################################################################
# APPLICATION CONFIGURATION
########################################################################

app = Flask(__name__)

app.secret_key = "CyberSecurityMajorProject"

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"
MODEL_FOLDER = "model"

ALLOWED_EXTENSIONS = {"csv"}

MAX_CONTENT_LENGTH = 100 * 1024 * 1024

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

logging.basicConfig(
    filename="system.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

########################################################################
# LOAD MACHINE LEARNING MODELS
########################################################################

print("=" * 70)
print("Loading Machine Learning Models...")
print("=" * 70)

svm_model = joblib.load(
    os.path.join(MODEL_FOLDER, "svm_model.pkl")
)

rf_model = joblib.load(
    os.path.join(MODEL_FOLDER, "random_forest_model.pkl")
)

scaler = joblib.load(
    os.path.join(MODEL_FOLDER, "scaler.pkl")
)

print("✓ Random Forest Loaded")
print("✓ SVM Loaded")
print("✓ Feature Scaler Loaded")
print("=" * 70)

########################################################################
# FEATURES
########################################################################

FEATURES = [

' Source Port',

' Destination Port',

' Protocol',

' Flow Duration',

' Total Fwd Packets',

' Total Backward Packets',

'Total Length of Fwd Packets',

' Total Length of Bwd Packets',

' Fwd Packet Length Max',

' Fwd Packet Length Min',

' Fwd Packet Length Mean',

' Fwd Packet Length Std',

'Bwd Packet Length Max',

' Bwd Packet Length Min',

' Bwd Packet Length Mean',

' Bwd Packet Length Std',

' Flow IAT Mean',

' Flow IAT Std',

' Flow IAT Max',

' Flow IAT Min',

'Fwd IAT Total',

' Fwd IAT Mean',

' Fwd IAT Std',

' Fwd IAT Max',

' Fwd IAT Min',

'Bwd IAT Total',

' Bwd IAT Mean',

' Bwd IAT Std',

' Bwd IAT Max',

' Bwd IAT Min',

'Fwd PSH Flags',

' Bwd PSH Flags',

' Fwd URG Flags',

' Bwd URG Flags',

' Fwd Header Length',

' Bwd Header Length',

'Fwd Packets/s',

' Bwd Packets/s',

' Min Packet Length',

' Max Packet Length',

' Packet Length Mean',

' Packet Length Std',

' Packet Length Variance',

'FIN Flag Count',

' SYN Flag Count',

' RST Flag Count',

' PSH Flag Count',

' ACK Flag Count',

' URG Flag Count',

' CWE Flag Count',

' ECE Flag Count'

]

########################################################################
# THREAD SETTINGS
########################################################################

NUM_THREADS = 10

########################################################################
# FILE VALIDATION
########################################################################

def allowed_file(filename):

    return (

        "." in filename and

        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

    )

########################################################################
# RISK CALCULATION
########################################################################

def calculate_risk(ddos_percent):

    if ddos_percent >= 80:

        return "CRITICAL"

    elif ddos_percent >= 60:

        return "HIGH"

    elif ddos_percent >= 30:

        return "MEDIUM"

    else:

        return "LOW"

########################################################################
# SYSTEM INFO
########################################################################

def system_information():

    return {

        "Framework": "Flask",

        "Language": "Python",

        "ML Models": "Random Forest + SVM",

        "Charts": "Matplotlib",

        "Prediction Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    }

########################################################################
# STATISTICS
########################################################################

def prediction_statistics(predictions):

    total = len(predictions)

    ddos = np.sum(predictions == "DDoS")

    benign = np.sum(predictions == "BENIGN")

    ddos_percent = round((ddos / total) * 100, 2)

    benign_percent = round((benign / total) * 100, 2)

    risk = calculate_risk(ddos_percent)

    return {

        "total": total,

        "ddos": ddos,

        "benign": benign,

        "ddos_percent": ddos_percent,

        "benign_percent": benign_percent,

        "risk": risk

    }

########################################################################
# PREPARE INPUT DATA
########################################################################

def prepare_input_data(df):
    df = df.copy()
    df.columns = [column.strip() for column in df.columns]

    feature_mapping = {}
    for column in df.columns:
        stripped_column = column.strip()
        if stripped_column in [feature.strip() for feature in FEATURES]:
            feature_mapping[stripped_column] = next(feature for feature in FEATURES if feature.strip() == stripped_column)

    if feature_mapping:
        df = df.rename(columns=feature_mapping)

    available_columns = [column for column in FEATURES if column in df.columns]
    if not available_columns:
        raise ValueError("The uploaded file does not contain any known network feature columns.")

    if len(available_columns) < 10:
        raise ValueError("The uploaded file does not contain enough matching feature columns for prediction.")

    X = df[available_columns]
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.dropna()

    if X.empty:
        raise ValueError("The uploaded file contains no usable numeric feature rows after cleaning.")

    return df, X

########################################################################
# MULTITHREADED SVM PREDICTION
########################################################################

def predict_svm_in_chunks(X_scaled):

    chunks = np.array_split(

        X_scaled,

        20

    )

    with ThreadPoolExecutor(

        max_workers=NUM_THREADS

    ) as executor:

        predictions = list(

            executor.map(

                svm_model.predict,

                chunks

            )

        )

    return np.concatenate(predictions)

########################################################################
# CHART GENERATION
########################################################################

def save_charts(predictions):

    labels = [

        "BENIGN",

        "DDoS"

    ]

    values = [

        np.sum(predictions == "BENIGN"),

        np.sum(predictions == "DDoS")

    ]

    plt.figure(figsize=(7,7))

    plt.pie(

        values,

        labels=labels,

        autopct="%1.1f%%",

        startangle=90,

        explode=(0,0.1)

    )

    plt.title("Prediction Distribution")

    plt.savefig(

        os.path.join(

            STATIC_FOLDER,

            "prediction_pie_chart.png"

        )

    )

    plt.close()

    plt.figure(figsize=(8,5))

    plt.bar(

        labels,

        values

    )

    plt.title("Prediction Count")

    plt.xlabel("Class")

    plt.ylabel("Count")

    plt.savefig(

        os.path.join(

            STATIC_FOLDER,

            "prediction_bar_chart.png"

        )

    )

    plt.close()
########################################################################
# MAIN ROUTE
########################################################################

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "GET":

        return render_template("ddos.html")

    start_time = time.time()

    try:

        ############################################################
        # CHECK FILE
        ############################################################

        if "file" not in request.files:

            flash("No file selected.", "danger")

            return redirect(url_for("index"))

        file = request.files["file"]

        if file.filename == "":

            flash("Please choose a CSV file.", "danger")

            return redirect(url_for("index"))

        if not allowed_file(file.filename):

            flash("Only CSV files are allowed.", "danger")

            return redirect(url_for("index"))

        ############################################################
        # SAVE FILE
        ############################################################

        filename = secure_filename(file.filename)

        filepath = os.path.join(

            app.config["UPLOAD_FOLDER"],

            filename

        )

        file.save(filepath)

        logging.info(f"Uploaded File : {filename}")

        ############################################################
        # READ CSV
        ############################################################

        df = pd.read_csv(filepath)

        dataset_rows = len(df)

        dataset_columns = len(df.columns)

        ############################################################
        # PREPARE DATA
        ############################################################

        original_df, X = prepare_input_data(df)

        X_scaled = scaler.transform(X)

        ############################################################
        # RANDOM FOREST
        ############################################################

        rf_prediction = rf_model.predict(

            X_scaled

        )

        ############################################################
        # SVM
        ############################################################

        svm_prediction = predict_svm_in_chunks(

            X_scaled

        )

        ############################################################
        # ENSEMBLE
        ############################################################

        prediction = np.where(

            (rf_prediction + svm_prediction) >= 1,

            "DDoS",

            "BENIGN"

        )

        ############################################################
        # SAVE PREDICTIONS
        ############################################################

        original_df = original_df.iloc[:len(prediction)].copy()

        original_df["Prediction"] = prediction

        ############################################################
        # STATISTICS
        ############################################################

        stats = prediction_statistics(

            prediction

        )

        total_records = stats["total"]

        ddos_count = stats["ddos"]

        benign_count = stats["benign"]

        ddos_percent = stats["ddos_percent"]

        benign_percent = stats["benign_percent"]

        risk = stats["risk"]

        ############################################################
        # SYSTEM INFORMATION
        ############################################################

        info = system_information()

        framework = info["Framework"]

        language = info["Language"]

        model_name = info["ML Models"]

        chart_library = info["Charts"]

        prediction_time = info["Prediction Time"]

        ############################################################
        # GENERATE CHARTS
        ############################################################

        save_charts(

            prediction

        )

        ############################################################
        # ACCURACY
        ############################################################

        accuracy = "N/A"

        report = "Ground Truth Labels Not Found."

        label_column = None

        for col in original_df.columns:

            if col.strip().lower() == "label":

                label_column = col

                break

        if label_column is not None:

            y_true = (

                original_df[label_column]

                .astype(str)

                .str.strip()

            )

            y_true = y_true.replace({

                "BENIGN":0,

                "DDoS":1

            })

            y_pred = np.where(

                prediction=="DDoS",

                1,

                0

            )

            accuracy = round(

                accuracy_score(

                    y_true,

                    y_pred

                )*100,

                2

            )

            report = classification_report(

                y_true,

                y_pred,

                target_names=[

                    "BENIGN",

                    "DDoS"

                ]

            )

        ############################################################
        # CREATE DOWNLOAD FILES
        ############################################################

        ddos_df = original_df[
            original_df["Prediction"]=="DDoS"
        ]

        benign_df = original_df[
            original_df["Prediction"]=="BENIGN"
        ]

        ddos_filename = "ddos_predictions.csv"

        benign_filename = "benign_predictions.csv"

        ddos_df.to_csv(

            os.path.join(

                STATIC_FOLDER,

                ddos_filename

            ),

            index=False

        )

        benign_df.to_csv(

            os.path.join(

                STATIC_FOLDER,

                benign_filename

            ),

            index=False

        )

        ############################################################
        # EXECUTION TIME
        ############################################################

        execution_time = round(

            time.time()-start_time,

            2

        )

        logging.info(
            f"Prediction Completed in {execution_time} Seconds"
        )

        ############################################################
        # RENDER DASHBOARD
        ############################################################

        return render_template(

            "results.html",

            accuracy=accuracy,

            report=report,

            total_records=total_records,

            ddos_count=ddos_count,

            benign_count=benign_count,

            ddos_percent=ddos_percent,

            benign_percent=benign_percent,

            risk=risk,

            ddos_csv=ddos_filename,

            benign_csv=benign_filename,

            dataset_rows=dataset_rows,

            dataset_columns=dataset_columns,

            execution_time=execution_time,

            framework=framework,

            language=language,

            model=model_name,

            charts=chart_library,

            prediction_time=prediction_time

        )

    ############################################################
    # ERROR HANDLING
    ############################################################

    except Exception as e:
        print(traceback.format_exc())
        logging.exception("Prediction failed")
        flash(f"Prediction failed: {e}", "danger")
        return render_template("ddos.html")

########################################################################
# DOWNLOAD FILES
########################################################################

@app.route("/download/<filename>")

def download_file(filename):

    return send_from_directory(

        STATIC_FOLDER,

        filename,

        as_attachment=True

    )

########################################################################
# ABOUT PAGE
########################################################################

@app.route("/about")

def about():

    information={

        "Project":"DDoS Attack Detection",

        "Developer":"Koppu Bhanu Prakash",

        "Framework":"Flask",

        "Language":"Python",

        "Machine Learning":"Random Forest + SVM",

        "Charts":"Matplotlib",

        "Frontend":"Bootstrap 5",

        "Version":"2.0"

    }

    return render_template(

        "about.html",

        info=information

    )

########################################################################
# HEALTH CHECK
########################################################################

@app.route("/health")

def health():

    return{

        "status":"Running",

        "application":"DDoS Detection",

        "time":datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    }

########################################################################
# 404 ERROR
########################################################################

@app.errorhandler(404)

def page_not_found(error):

    return(

        render_template(

            "404.html"

        ),

        404

    )

########################################################################
# 500 ERROR
########################################################################

@app.errorhandler(500)

def internal_server_error(error):

    return(

        render_template(

            "500.html"

        ),

        500

    )

########################################################################
# START APPLICATION
########################################################################

if __name__=="__main__":

    print("="*70)

    print("DDoS Detection System Started")

    print("="*70)

    print("Dashboard : http://127.0.0.1:5000")

    print("="*70)

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True

    )