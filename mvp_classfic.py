#!/usr/bin/env python3
"""
MVP Classificador KML/KMZ com suporte CUDA (XGBoost GPU se disponível).
Estrutura esperada:
dataset/
 ├── label1/
 │    ├── arquivo1.kml
 │    └── arquivo2.kmz
 └── label2/
      ├── arquivo1.kml
"""

import os
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

# ML
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# ---------------- Config ----------------
DATASET_DIR = Path("dataset")
MODEL_DIR = Path("model_out")
MODEL_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42
TEST_SIZE = 0.2
TFIDF_MAX_FEATURES = 128

# ---------------- Funções utilitárias ----------------

def extract_features(path: Path):
    """Extrai features agregadas de um arquivo KML ou KMZ"""
    # abre KML ou KMZ
    if path.suffix.lower() == ".kmz":
        with zipfile.ZipFile(path, 'r') as z:
            kml_file = [f for f in z.namelist() if f.endswith(".kml")][0]
            with z.open(kml_file) as f:
                tree = ET.parse(f)
    else:
        tree = ET.parse(path)

    root = tree.getroot()
    ns = {"kml": "http://www.opengis.net/kml/2.2"}

    placemarks = root.findall(".//kml:Placemark", ns)
    n_points = n_lines = n_polygons = 0
    texts = []

    for pm in placemarks:
        name = pm.find("kml:name", ns)
        if name is not None and name.text:
            texts.append(name.text)
        if pm.find(".//kml:Point", ns) is not None:
            n_points += 1
        if pm.find(".//kml:LineString", ns) is not None:
            n_lines += 1
        if pm.find(".//kml:Polygon", ns) is not None:
            n_polygons += 1

    total = n_points + n_lines + n_polygons
    return {
        "filepath": str(path),
        "n_points": n_points,
        "n_lines": n_lines,
        "n_polygons": n_polygons,
        "ratio_points": n_points/total if total else 0,
        "ratio_lines": n_lines/total if total else 0,
        "ratio_polygons": n_polygons/total if total else 0,
        "n_placemarks": len(placemarks),
        "text": " ".join(texts)
    }

def build_dataset(dataset_dir: Path):
    """Percorre subpastas e constrói dataframe com features + labels"""
    rows = []
    for label_dir in dataset_dir.iterdir():
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for file in label_dir.iterdir():
            if file.suffix.lower() not in (".kml", ".kmz"):
                continue
            try:
                feats = extract_features(file)
                feats["label"] = label
                rows.append(feats)
            except Exception as e:
                print(f"[WARN] falha ao processar {file}: {e}")
    df = pd.DataFrame(rows)
    return df

# ---------------- Main ----------------
def main():
    print("1) Construindo dataset a partir de:", DATASET_DIR)
    df = build_dataset(DATASET_DIR)
    if df.empty:
        print("Nenhum arquivo encontrado em", DATASET_DIR)
        return
    print(f"[INFO] {len(df)} arquivos carregados. Labels:", df['label'].unique().tolist())
    df.to_csv(MODEL_DIR / "dataset_summary.csv", index=False)

    # ---------------- Preparar features ----------------
    numeric_features = ["n_points","n_lines","n_polygons","ratio_points","ratio_lines","ratio_polygons","n_placemarks"]
    text_feature = "text"
    X = df[numeric_features + [text_feature]]
    y = df["label"]
    # Codifica os labels para valores numéricos
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numeric_features),
        ("text", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES), text_feature)
    ])

    # ---------------- Detectar GPU XGBoost ----------------
    use_gpu = False
    try:
        bst = xgb.XGBClassifier(tree_method="gpu_hist", n_estimators=200, random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='mlogloss')
        use_gpu = True
        print("[INFO] GPU detectada: usando XGBoost GPU (gpu_hist).")
    except Exception:
        bst = xgb.XGBClassifier(tree_method="hist", n_estimators=200, random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='mlogloss')
        print("[INFO] GPU não disponível: usando XGBoost CPU (hist).")

    pipeline = Pipeline([
        ("pre", preprocessor),
        ("clf", bst)
    ])

    rng = np.random.default_rng(RANDOM_STATE)
    perm = rng.permutation(len(X))
    X_shuffled = X.iloc[perm].reset_index(drop=True)
    y_array = np.asarray(y_encoded)
    y_shuffled = y_array[perm]
    X_train, X_test, y_train, y_test = train_test_split(
        X_shuffled, y_shuffled, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_shuffled
    )
    print("[INFO] Treinando modelo...")
    pipeline.fit(X_train, y_train)

    print("[INFO] Avaliando modelo...")
    y_pred = pipeline.predict(X_test)
    # Decodifica os labels para o relatório
    y_test_labels = le.inverse_transform(y_test)
    y_pred_labels = le.inverse_transform(y_pred)
    print("\n--- Classification report ---")
    print(classification_report(y_test_labels, y_pred_labels, digits=4))
    print("--- Confusion matrix ---")
    print(confusion_matrix(y_test_labels, y_pred_labels))

    # ---------------- Salvar artefatos ----------------
    joblib.dump({"pipeline": pipeline, "label_encoder": le}, MODEL_DIR / "kml_classifier_pipeline.joblib")
    print(f"[INFO] Modelo e pipeline salvos em {MODEL_DIR}/kml_classifier_pipeline.joblib")
    print("[INFO] Pronto.")

if __name__ == "__main__":
    main()