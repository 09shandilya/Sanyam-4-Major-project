requirements.txt
pandas
numpy
scikit-learn
joblib
scapy

..................................................................................................................................

# generate_synthetic.py
import pandas as pd
import numpy as np
import random

def generate_row(label):
    # features:
    # duration, src_bytes, dst_bytes, protocol (0:TCP,1:UDP,2:ICMP), flag (0-3), pkt_count, pkt_size_mean
    duration = round(random.expovariate(1/2.0), 3)  # in seconds
    src_bytes = int(abs(np.random.normal(2000, 1500)))
    dst_bytes = int(abs(np.random.normal(1500, 1200)))
    protocol = random.choices([0,1,2], weights=[0.7,0.25,0.05])[0]
    flag = random.randint(0,3)
    pkt_count = max(1, int(abs(np.random.normal(10, 6))))
    pkt_size_mean = max(50, int(abs(np.random.normal(500, 200))))

    # add anomaly patterns for malicious labels
    if label == 1:  # malicious
        # e.g., DDoS-like: many small packets, many src_bytes or repeated pattern
        if random.random() < 0.5:
            pkt_count = pkt_count * random.randint(5,20)
            pkt_size_mean = max(40, int(pkt_size_mean * random.uniform(0.2,0.6)))
            src_bytes = int(src_bytes * random.uniform(0.1,0.6))
        else:
            # data exfiltration like: high dst_bytes
            dst_bytes = dst_bytes * random.randint(5,15)
            duration = duration * random.uniform(0.5,3.0)

    return {
        "duration": duration,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "protocol": protocol,
        "flag": flag,
        "pkt_count": pkt_count,
        "pkt_size_mean": pkt_size_mean,
        "label": label
    }

def generate_dataset(n_normal=2000, n_mal=500, out_csv="network_traffic.csv"):
    rows = []
    for _ in range(n_normal):
        rows.append(generate_row(0))
    for _ in range(n_mal):
        rows.append(generate_row(1))
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} rows to {out_csv}")

if __name__ == "__main__":
    generate_dataset()

.............................................................................................................................

# utils.py
import pandas as pd

FEATURE_COLUMNS = ["duration", "src_bytes", "dst_bytes", "protocol", "flag", "pkt_count", "pkt_size_mean"]

def df_features_from_row(row_dict):
    # ensures same column order & returns as DataFrame
    df = pd.DataFrame([row_dict], columns=FEATURE_COLUMNS)
    return df

def packet_to_features(pkt):
    """
    Minimal and best-effort feature extraction from a scapy packet.
    Returns a dict matching FEATURE_COLUMNS. Features are approximations:
    - duration: 0 (per-packet; real flow requires aggregation)
    - src_bytes / dst_bytes: use packet length as proxy
    - protocol: 0 TCP, 1 UDP, 2 ICMP, 3 other
    - flag: TCP flags mapped to small int
    - pkt_count: 1 (per packet)
    - pkt_size_mean: length
    """
    length = len(pkt)
    protocol = 3
    flag = 0
    try:
        if pkt.haslayer("TCP"):
            protocol = 0
            tcp = pkt.getlayer("TCP")
            # map some common flags to small integers
            flags = str(tcp.flags)
            flag_map = {'S':1, 'SA':2, 'A':3, 'F':4, 'R':5}
            flag = flag_map.get(flags, 0)
        elif pkt.haslayer("UDP"):
            protocol = 1
        elif pkt.haslayer("ICMP"):
            protocol = 2
    except Exception:
        protocol = 3

    return {
        "duration": 0.0,
        "src_bytes": length,
        "dst_bytes": 0,
        "protocol": protocol,
        "flag": flag,
        "pkt_count": 1,
        "pkt_size_mean": length
    }

...............................................................................................................................................

# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

DATA_CSV = "network_traffic.csv"
MODEL_PATH = "models/ids_model.joblib"

def load_data(csv_path=DATA_CSV):
    df = pd.read_csv(csv_path)
    # Basic cleaning
    df = df.dropna()
    X = df.drop(columns=["label"])
    y = df["label"].astype(int)
    return X, y

def train_and_save(model_name="rf"):
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    if model_name == "rf":
        clf = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
    elif model_name == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(64,32), max_iter=200, random_state=42)
    else:
        raise ValueError("Unsupported model_name")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf)
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, preds))
    print("Classification report:")
    print(classification_report(y_test, preds))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    # Choose model_name="rf" or "mlp"
    train_and_save(model_name="rf")

.............................................................................................................................................

# realtime_detector.py
import joblib
import time
from scapy.all import sniff
from utils import packet_to_features, df_features_from_row, FEATURE_COLUMNS
import os

MODEL_PATH = "models/ids_model.joblib"

ALERT_THRESHOLD = 0.5  # not used for RF; but kept if using probabilistic model

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run train_model.py first.")
    return joblib.load(MODEL_PATH)

model = None

def process_packet(pkt):
    global model
    try:
        feat = packet_to_features(pkt)
        df = df_features_from_row(feat)
        pred = model.predict(df)[0]
        # If model supports predict_proba:
        proba = None
        try:
            proba = model.predict_proba(df)[0]
            score = max(proba)
        except Exception:
            score = None

        if pred == 1:
            # alert
            src = pkt.getlayer(1).src if hasattr(pkt.getlayer(1), 'src') else "unknown"
            dst = pkt.getlayer(1).dst if hasattr(pkt.getlayer(1), 'dst') else "unknown"
            print("="*50)
            print(f"ALERT: Malicious packet detected at {time.ctime()}")
            print(f"Src: {src} -> Dst: {dst}")
            print(f"Predicted label: {pred}, score: {score}")
            print(f"Features: {feat}")
            print("="*50)
        else:
            print(f"[{time.ctime()}] benign packet | features: {feat}")
    except Exception as e:
        print("Error processing packet:", e)

def main(interface=None, count=0):
    global model
    model = load_model()
    print("Model loaded. Starting sniffing. Press Ctrl+C to stop.")
    # sniff continuously; be careful: root required and can be noisy
    sniff(iface=interface, prn=process_packet, store=False, count=count)

if __name__ == "__main__":
    # Optional: set interface or leave None to sniff default
    main(interface=None, count=0)

........................................................................................................................................................

# offline_detector.py
import pandas as pd
import joblib
import os

MODEL_PATH = "models/ids_model.joblib"
INPUT_CSV = "network_traffic_to_check.csv"  # a CSV with the same feature columns

def run(input_csv=INPUT_CSV):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Train the model first.")
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(input_csv)
    X = df.copy()
    preds = model.predict(X)
    df["predicted_label"] = preds
    print(df[["predicted_label"] + list(X.columns)].head())
    df.to_csv("classified_"+input_csv, index=False)
    print("Saved results to", "classified_"+input_csv)

if __name__ == "__main__":
    run()

..............................................................................................................................................................