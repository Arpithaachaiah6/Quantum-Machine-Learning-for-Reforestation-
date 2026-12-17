# %% [markdown]
# # Reforestation suitability mapping using Classical SVM and QSVM
# # Corrected spatial mapping version
#
# TERMINOLOGY USED THROUGHOUT THIS SCRIPT AND THE PAPER:
#   1. Original geospatial samples
#        = the approximately 500 labelled geographic observations exported
#          for model development before train/test partitioning.
#
#   2. Balanced model-training dataset
#        = the training subset after PCA transformation and SMOTE balancing.
#          These are the samples used to fit the final Classical SVM and QSVM models.
#
#   3. Independent test samples
#        = the stratified hold-out subset (TEST_SIZE = 0.20, approximately 20%
#          of the usable original geospatial samples) used only for final evaluation.
#
#   4. Spatial prediction cells
#        = the non-overlapping 5-km tessellation used for final mapping.
#          These cells are NOT model-training samples.
#
#
# This LOCAL-ONLY version removes Google Earth Engine completely.
#
# Spatial workflow:
#   1. Builds a true non-overlapping 5-km tessellation in EPSG:32643.
#   2. Intersects that tessellation with the official Kodagu boundary.
#   3. Reads the already-exported local 5-km spatial-prediction predictor CSV.
#   4. Transfers the nearest local predictor record to each spatial prediction cell.
#   5. Applies the SAME fitted StandardScaler -> MinMaxScaler -> PCA pipeline.
#   6. Predicts with Linear SVM, RBF SVM, Pauli QSVM and ZZ QSVM.
#   7. Computes exact vector-based suitable/unsuitable area statistics.
#   8. Writes ArcGIS-compatible GeoTIFFs for all four models.
#   9. Keeps the interactive HTML maps and 600-DPI static publication maps.
#
# Required local input files in DATASET_DIR:
#   Kodagu_QML_training_2024_2025.csv
#   Kodagu_QSVM_grid_2024_2025_5km.csv
#
# Required predictor columns:
#   NDVI, Rainfall, Slope, Soil_pH, SOC
#
# Required target column:
#   Suitability_Primary    0 = Unsuitable, 1 = Suitable
#
# IMPORTANT:
# The local 5-km spatial-prediction predictor CSV was previously exported from Earth Engine, but this
# script itself makes NO Earth Engine/API/authentication request.
#
# Install once in the SAME Python environment used by VS Code/Jupyter:
# python -m pip install numpy pandas matplotlib rasterio scikit-learn imbalanced-learn folium requests shapely pyproj qiskit==2.2.3 qiskit-machine-learning==0.9.0

# %%
# =====================================================================
# BLOCK 1 — IMPORTS AND SETTINGS
# =====================================================================

from pathlib import Path
import json
import math
import sys
import time
import warnings
import subprocess
import importlib.util
from importlib import metadata

# ---------------------------------------------------------------------
# AUTOMATIC DEPENDENCY CHECK / INSTALL
# ---------------------------------------------------------------------
# This block installs missing packages into the SAME Python interpreter
# that is executing this script. This prevents errors such as:
# ModuleNotFoundError: No module named 'shapely'

MODULE_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "requests": "requests",
    "sklearn": "scikit-learn",
    "imblearn": "imbalanced-learn",
    "folium": "folium",
    "shapely": "shapely",
    "pyproj": "pyproj",
    "rasterio": "rasterio",
}

missing_packages = [
    package_name
    for module_name, package_name in MODULE_PACKAGES.items()
    if importlib.util.find_spec(module_name) is None
]

# The code below uses APIs from these Qiskit versions. If Qiskit is not
# installed, install the tested versions automatically.
if importlib.util.find_spec("qiskit") is None:
    missing_packages.append("qiskit==2.2.3")
if importlib.util.find_spec("qiskit_machine_learning") is None:
    missing_packages.append("qiskit-machine-learning==0.9.0")

if missing_packages:
    print("Missing Python packages detected:")
    for pkg in missing_packages:
        print("  -", pkg)
    print("\nInstalling them into this Python environment:")
    print(sys.executable)
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade", *missing_packages]
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Automatic package installation failed. Run this command in the same "
            "Command Prompt and then rerun the script:\n\n"
            f'"{sys.executable}" -m pip install --upgrade ' + " ".join(missing_packages)
        ) from exc
    print("\nPackage installation completed successfully.\n")
else:
    print("All required Python packages are already installed.")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon, Patch
import requests

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import folium
from folium.plugins import Fullscreen

from shapely.geometry import Point, box, shape, mapping
from shapely.ops import unary_union, transform as shapely_transform
from pyproj import Transformer

import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.enums import Resampling

from qiskit.circuit.library import pauli_feature_map, zz_feature_map
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.utils import algorithm_globals

warnings.filterwarnings("ignore")

SEED = 42
SAVE_DPI = 600
TEST_SIZE = 0.20
N_COMPONENTS = 3
PAULI_REPS = 2
ZZ_REPS = 16
QSVM_C = 1.0
GRID_CELL_SIZE_M = 5000.0
GRID_CRS = "EPSG:32643"

# Local-only spatial predictor transfer.
# Each exact tessellation cell receives predictors from the nearest point
# in Kodagu_QSVM_grid_2024_2025_5km.csv.
MAX_NEAREST_SOURCE_DISTANCE_M = 6000.0

# GeoTIFF rasterization resolution.
# The MODEL support remains 5 km. A 250-m rasterization pixel is used only
# to represent the clipped Kodagu boundary cleanly in ArcGIS.
GEOTIFF_PIXEL_SIZE_M = 250.0
GEOTIFF_NODATA = 255

np.random.seed(SEED)
algorithm_globals.random_seed = SEED

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": SAVE_DPI,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

print("Python:", sys.version.split()[0])
print("Imports completed successfully.")

# %%
# =====================================================================
# BLOCK 2 — ONLY REQUIRED LOCAL PATHS
# =====================================================================

DATASET_DIR = Path(r"A:\Research\Quantum\Reforestation") 
OUTPUT_DIR = DATASET_DIR / "Reforestation_Suitability_QSVM_Outputs"
FIGURE_DIR = OUTPUT_DIR / "Figures"
REPORT_DIR = OUTPUT_DIR / "Reports"
GEOTIFF_DIR = OUTPUT_DIR / "GeoTIFF_ArcGIS"

for folder in (OUTPUT_DIR, FIGURE_DIR, REPORT_DIR, GEOTIFF_DIR):
    folder.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = DATASET_DIR / "Kodagu_QML_training_2024_2025.csv"
GRID_CSV = DATASET_DIR / "Kodagu_QSVM_grid_2024_2025_5km.csv"
BOUNDARY_CACHE = OUTPUT_DIR / "Kodagu_District_Boundary_2024.geojson"

# Generated by the corrected spatial section; this is NOT an input file.
EXACT_GRID_CSV = REPORT_DIR / "13_Kodagu_Exact_UTM5km_Cell_Predictors_2024_2025.csv"
EXACT_GRID_GEOJSON = REPORT_DIR / "14_Kodagu_Exact_UTM5km_Tessellation.geojson"

if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Dataset folder does not exist: {DATASET_DIR}")
if not TRAIN_CSV.exists():
    raise FileNotFoundError(f"Original geospatial-sample CSV not found: {TRAIN_CSV}")
if not GRID_CSV.exists():
    raise FileNotFoundError(
        "5-km spatial-prediction predictor CSV not found. This local-only version needs:\n"
        f"{GRID_CSV}\n"
        "Required columns: longitude, latitude, NDVI, Rainfall, Slope, Soil_pH, SOC."
    )


def save_figure(fig, filename):
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    print("Saved figure:", path)
    return path


print("Original geospatial-sample CSV:", TRAIN_CSV)
print("5-km spatial-prediction predictor CSV:", GRID_CSV)
print("Spatial prediction cell CRS:", GRID_CRS)
print("ArcGIS GeoTIFF folder:", GEOTIFF_DIR)
print("Output folder:", OUTPUT_DIR)


# Save the terminology convention used in figures, tables and the paper.
terminology_df = pd.DataFrame([
    {
        "Term": "Original geospatial samples",
        "Definition": (
            "Approximately 500 labelled geographic observations before "
            "model-development/independent-test partitioning."
        ),
    },
    {
        "Term": "Balanced model-training dataset",
        "Definition": (
            "Model-training subset after preprocessing, PCA and SMOTE balancing; "
            "used to fit the final Classical SVM and QSVM models."
        ),
    },
    {
        "Term": "Independent test samples",
        "Definition": (
            "Stratified hold-out subset equal to approximately 20% of the usable "
            "original geospatial samples; used only for final evaluation."
        ),
    },
    {
        "Term": "Spatial prediction cells",
        "Definition": (
            "Non-overlapping 5-km tessellation used for mapping; these cells are "
            "not model-training samples."
        ),
    },
])

terminology_df.to_csv(
    REPORT_DIR / "00_Terminology_Convention.csv",
    index=False,
)


# %%
# =====================================================================
# BLOCK 3 — LOAD AND VALIDATE ORIGINAL GEOSPATIAL SAMPLES
# =====================================================================

FEATURES = ["NDVI", "Rainfall", "Slope", "Soil_pH", "SOC"]
LABEL = "Suitability_Primary"
CLASS_NAMES = {0: "Unsuitable", 1: "Suitable"}

train_df = pd.read_csv(TRAIN_CSV)
train_df.columns = [str(c).strip() for c in train_df.columns]

required_training = FEATURES + [LABEL]
missing_training = [c for c in required_training if c not in train_df.columns]
if missing_training:
    raise ValueError(
        f"Original geospatial-sample CSV is missing required columns: {missing_training}\n"
        f"Available columns: {list(train_df.columns)}"
    )

for col in required_training:
    train_df[col] = pd.to_numeric(train_df[col], errors="coerce")

rows_before = len(train_df)
train_df = train_df.dropna(subset=required_training).copy().reset_index(drop=True)
train_df[LABEL] = train_df[LABEL].astype(int)

if sorted(train_df[LABEL].unique().tolist()) != [0, 1]:
    raise ValueError(
        f"{LABEL} must contain exactly 0 and 1. "
        f"Observed labels: {sorted(train_df[LABEL].unique().tolist())}"
    )

class_counts = train_df[LABEL].value_counts().sort_index()
if class_counts.min() < 5:
    raise ValueError(
        "At least 5 valid samples are required in each class for a reliable "
        "stratified model-development/test partitioning, cross-validation and SMOTE."
    )

print("Original geospatial samples before cleaning:", rows_before)
print("Usable original geospatial samples:", len(train_df))
print("Original geospatial-sample class counts:")
print(class_counts.rename(index=CLASS_NAMES))

train_df.to_csv(REPORT_DIR / "01_Clean_Training_Dataset.csv", index=False)
train_df[FEATURES].describe().T.to_csv(REPORT_DIR / "02_Training_Feature_Summary.csv")
class_counts.rename_axis("Class").reset_index(name="Count").to_csv(
    REPORT_DIR / "03_Training_Class_Distribution.csv", index=False
)

# %%
# =====================================================================
# BLOCK 4 — MODEL-DEVELOPMENT / INDEPENDENT-TEST PARTITION
# =====================================================================

X = train_df[FEATURES].to_numpy(dtype=np.float64)
y = train_df[LABEL].to_numpy(dtype=np.int64)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y,
)

train_counts = dict(zip(*np.unique(y_train, return_counts=True)))
test_counts = dict(zip(*np.unique(y_test, return_counts=True)))

if min(train_counts.values()) < 4:
    raise ValueError(
        "The model-training subset contains too few original geospatial samples in one class. "
        "Increase the dataset size or reduce TEST_SIZE."
    )

print("Model-training subset before SMOTE:", len(y_train), train_counts)
print("Independent test samples:", len(y_test), test_counts)

pd.DataFrame([
    {
        "Subset": "Model-training subset before SMOTE",
        "Total": len(y_train),
        "Unsuitable_0": train_counts.get(0, 0),
        "Suitable_1": train_counts.get(1, 0),
    },
    {
        "Subset": "Independent test samples",
        "Total": len(y_test),
        "Unsuitable_0": test_counts.get(0, 0),
        "Suitable_1": test_counts.get(1, 0),
    },
]).to_csv(REPORT_DIR / "04_Train_Test_Distribution.csv", index=False)

# %%
# =====================================================================
# BLOCK 5 — PREPROCESSING: STANDARDIZE → MINMAX [-1,1] → PCA
# =====================================================================

if min(X_train.shape[0], X_train.shape[1]) < N_COMPONENTS:
    raise ValueError(
        f"PCA needs at least {N_COMPONENTS} usable dimensions; X_train={X_train.shape}."
    )

standardizer = StandardScaler()
X_train_std = standardizer.fit_transform(X_train)
X_test_std = standardizer.transform(X_test)

minmax = MinMaxScaler(feature_range=(-1, 1))
X_train_scaled = minmax.fit_transform(X_train_std)
X_test_scaled = minmax.transform(X_test_std)

pca = PCA(n_components=N_COMPONENTS)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

explained_variance = pca.explained_variance_ratio_ * 100.0
cumulative_variance = np.cumsum(explained_variance)

pca_df = pd.DataFrame({
    "Principal_Component": [f"PC{i+1}" for i in range(N_COMPONENTS)],
    "Variance_Explained_Percent": explained_variance,
    "Cumulative_Variance_Percent": cumulative_variance,
})
pca_df.to_csv(REPORT_DIR / "05_PCA_Explained_Variance.csv", index=False)
print(pca_df.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.2, 5.2))
pcs = np.arange(1, N_COMPONENTS + 1)
bars = ax.bar(pcs, explained_variance, edgecolor="black", linewidth=0.5)
ax.set_xlabel("Principal Component")
ax.set_ylabel("Variance Explained (%)")
ax.set_title("Principal Component vs Variance Explained")
ax.set_xticks(pcs)
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
for bar, value in zip(bars, explained_variance):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.4,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=9,
    )
fig.tight_layout()
save_figure(fig, "01_Principal_Component_vs_Variance_Explained.png")
plt.show()
plt.close(fig)

# %%
# =====================================================================
# BLOCK 6 — BALANCED-ACCURACY CROSS-VALIDATION FOR CLASSICAL SVM
# =====================================================================
# Balanced accuracy is intentionally used here. Ordinary accuracy can select a
# model that predicts mostly the majority class and still appears to perform well.

minimum_class_count = int(np.bincount(y_train).min())
CV_FOLDS = min(5, minimum_class_count)
if CV_FOLDS < 2:
    raise ValueError("At least two CV folds are required.")

approx_minority_cv_train = int(
    np.floor(minimum_class_count * (CV_FOLDS - 1) / CV_FOLDS)
)
if approx_minority_cv_train < 2:
    raise ValueError("Too few minority samples for SMOTE inside CV folds.")

CV_SMOTE_K = min(5, approx_minority_cv_train - 1)
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

SVM_CONFIGS = [
    {"name": "Linear C=0.1", "kernel": "linear", "C": 0.1, "gamma": "scale"},
    {"name": "Linear C=1",   "kernel": "linear", "C": 1.0, "gamma": "scale"},
    {"name": "Linear C=10",  "kernel": "linear", "C": 10.0, "gamma": "scale"},
    {"name": "RBF C=0.1",    "kernel": "rbf", "C": 0.1, "gamma": "scale"},
    {"name": "RBF C=1",      "kernel": "rbf", "C": 1.0, "gamma": "scale"},
    {"name": "RBF C=10",     "kernel": "rbf", "C": 10.0, "gamma": "scale"},
]

cv_records = []
for cfg in SVM_CONFIGS:
    fold_pipeline = ImbPipeline(steps=[
        ("standardizer", StandardScaler()),
        ("minmax", MinMaxScaler(feature_range=(-1, 1))),
        ("pca", PCA(n_components=N_COMPONENTS)),
        ("smote", SMOTE(random_state=SEED, k_neighbors=CV_SMOTE_K)),
        ("svc", SVC(kernel=cfg["kernel"], C=cfg["C"], gamma=cfg["gamma"])),
    ])

    scores = cross_val_score(
        fold_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=1,
    )

    row = {
        "Configuration": cfg["name"],
        "Kernel": cfg["kernel"],
        "C": cfg["C"],
        "Gamma": cfg["gamma"],
        "CV_Mean_Balanced_Accuracy": scores.mean(),
        "CV_Std_Balanced_Accuracy": scores.std(ddof=1) if len(scores) > 1 else 0.0,
    }
    for i, score in enumerate(scores, start=1):
        row[f"Fold_{i}"] = score
    cv_records.append(row)

cv_results = pd.DataFrame(cv_records).sort_values(
    "CV_Mean_Balanced_Accuracy", ascending=False
).reset_index(drop=True)
cv_results.to_csv(REPORT_DIR / "06_Classical_SVM_Cross_Validation.csv", index=False)

print("\nClassical SVM cross-validation:")
print(cv_results.round(4).to_string(index=False))

plot_df = cv_results.sort_values("CV_Mean_Balanced_Accuracy", ascending=True)
fig, ax = plt.subplots(figsize=(8.4, 5.8))
ax.barh(
    plot_df["Configuration"],
    plot_df["CV_Mean_Balanced_Accuracy"],
    xerr=plot_df["CV_Std_Balanced_Accuracy"],
    capsize=4,
    edgecolor="black",
    linewidth=0.5,
)
ax.set_xlabel(f"Balanced Accuracy ({CV_FOLDS}-fold CV)")
ax.set_ylabel("Classical SVM Configuration")
ax.set_title("Cross-Validation Scores for Classical SVM Configurations")
ax.set_xlim(0, 1.05)
ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.35)
for ypos, value in enumerate(plot_df["CV_Mean_Balanced_Accuracy"]):
    ax.text(min(value + 0.015, 1.01), ypos, f"{value:.3f}", va="center", fontsize=9)
fig.tight_layout()
save_figure(fig, "02_Classical_SVM_Cross_Validation_Scores.png")
plt.show()
plt.close(fig)

best_linear_row = (
    cv_results[cv_results["Kernel"] == "linear"]
    .sort_values("CV_Mean_Balanced_Accuracy", ascending=False)
    .iloc[0]
)
best_rbf_row = (
    cv_results[cv_results["Kernel"] == "rbf"]
    .sort_values("CV_Mean_Balanced_Accuracy", ascending=False)
    .iloc[0]
)

best_linear_C = float(best_linear_row["C"])
best_rbf_C = float(best_rbf_row["C"])

print("Best Linear SVM C:", best_linear_C)
print("Best RBF SVM C:", best_rbf_C)

# %%
# =====================================================================
# BLOCK 7 — CREATE BALANCED MODEL-TRAINING DATASET WITH SMOTE
# =====================================================================

minority_train_count = int(np.bincount(y_train).min())
SMOTE_K = min(5, minority_train_count - 1)
smote = SMOTE(random_state=SEED, k_neighbors=SMOTE_K)
X_train_smote, y_train_smote = smote.fit_resample(X_train_pca, y_train)

print("Model-training subset before SMOTE:", dict(zip(*np.unique(y_train, return_counts=True))))
print("Balanced model-training dataset after SMOTE:", dict(zip(*np.unique(y_train_smote, return_counts=True))))

pd.DataFrame([
    {
        "Stage": "Model-training subset before SMOTE",
        "Total": len(y_train),
        "Unsuitable_0": int(np.sum(y_train == 0)),
        "Suitable_1": int(np.sum(y_train == 1)),
    },
    {
        "Stage": "Balanced model-training dataset after SMOTE",
        "Total": len(y_train_smote),
        "Unsuitable_0": int(np.sum(y_train_smote == 0)),
        "Suitable_1": int(np.sum(y_train_smote == 1)),
    },
]).to_csv(REPORT_DIR / "07_SMOTE_Distribution.csv", index=False)

# %%
# =====================================================================
# BLOCK 8 — MODEL EVALUATION
# =====================================================================

results = []
model_predictions = {}
models = {}
model_warnings = []


def safe_name(text):
    result = str(text)
    for old, new in [
        (" ", "_"), ("-", "_"), ("(", ""), (")", ""),
        (",", ""), ("=", "_"), ("/", "_"), ("\\", "_")
    ]:
        result = result.replace(old, new)
    return result


def evaluate_model(name, model, Xtr, ytr, Xte, yte):
    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    train_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = np.asarray(model.predict(Xte), dtype=int)
    predict_seconds = time.perf_counter() - t0

    unique_pred = np.unique(pred)
    if len(unique_pred) == 1:
        warning = (
            f"WARNING: {name} predicts only class {int(unique_pred[0])} "
            "on the independent test samples. Do not interpret its spatial map as reliable."
        )
        print(warning)
        model_warnings.append(warning)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(yte, pred),
        "Balanced_Accuracy": balanced_accuracy_score(yte, pred),
        "Precision_Suitable": precision_score(yte, pred, pos_label=1, zero_division=0),
        "Recall_Suitable": recall_score(yte, pred, pos_label=1, zero_division=0),
        "F1_Suitable": f1_score(yte, pred, pos_label=1, zero_division=0),
        "Macro_F1": f1_score(yte, pred, average="macro", zero_division=0),
        "Train_s": train_seconds,
        "Predict_s": predict_seconds,
    }
    print(pd.Series(metrics).to_string())

    report = classification_report(
        yte,
        pred,
        labels=[0, 1],
        target_names=["Unsuitable", "Suitable"],
        digits=4,
        zero_division=0,
    )
    print("\n" + report)

    tag = safe_name(name)
    with open(REPORT_DIR / f"{tag}_Classification_Report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(yte, pred, labels=[0, 1])
    pd.DataFrame(
        cm,
        index=["Actual_Unsuitable", "Actual_Suitable"],
        columns=["Pred_Unsuitable", "Pred_Suitable"],
    ).to_csv(REPORT_DIR / f"{tag}_Confusion_Matrix.csv")

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Unsuitable", "Suitable"],
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(name)
    fig.tight_layout()
    save_figure(fig, f"CM_{tag}.png")
    plt.show()
    plt.close(fig)

    models[name] = model
    model_predictions[name] = pred
    results.append(metrics)


# %%
# =====================================================================
# BLOCK 9 — CLASSICAL SVM MODELS
# =====================================================================

linear_model_name = f"Classical SVM - Linear (C={best_linear_C:g})"
svm_linear = SVC(kernel="linear", C=best_linear_C)
evaluate_model(
    linear_model_name,
    svm_linear,
    X_train_smote,
    y_train_smote,
    X_test_pca,
    y_test,
)

rbf_model_name = f"Classical SVM - RBF (C={best_rbf_C:g}, gamma=scale)"
svm_rbf = SVC(kernel="rbf", C=best_rbf_C, gamma="scale")
evaluate_model(
    rbf_model_name,
    svm_rbf,
    X_train_smote,
    y_train_smote,
    X_test_pca,
    y_test,
)

# %%
# =====================================================================
# BLOCK 10 — PAULI FEATURE MAP QSVM
# =====================================================================

pauli_map = pauli_feature_map(
    feature_dimension=N_COMPONENTS,
    reps=PAULI_REPS,
    paulis=["X", "Y", "Z"],
)
pauli_kernel = FidelityStatevectorKernel(
    feature_map=pauli_map,
    shots=None,
    enforce_psd=True,
)
qsvc_pauli = QSVC(quantum_kernel=pauli_kernel, C=QSVM_C)
pauli_model_name = f"QSVM - PauliFeatureMap ({N_COMPONENTS} qubits, reps={PAULI_REPS})"

evaluate_model(
    pauli_model_name,
    qsvc_pauli,
    X_train_smote,
    y_train_smote,
    X_test_pca,
    y_test,
)

# %%
# =====================================================================
# BLOCK 11 — ZZ FEATURE MAP QSVM
# =====================================================================

zz_map = zz_feature_map(
    feature_dimension=N_COMPONENTS,
    reps=ZZ_REPS,
    entanglement="full",
)
zz_kernel = FidelityStatevectorKernel(
    feature_map=zz_map,
    shots=None,
    enforce_psd=True,
)
qsvc_zz = QSVC(quantum_kernel=zz_kernel, C=QSVM_C)
zz_model_name = f"QSVM - ZZFeatureMap ({N_COMPONENTS} qubits, reps={ZZ_REPS})"

evaluate_model(
    zz_model_name,
    qsvc_zz,
    X_train_smote,
    y_train_smote,
    X_test_pca,
    y_test,
)

# %%
# =====================================================================
# BLOCK 12 — PAULI QSVM KERNEL FOR BALANCED MODEL-TRAINING DATASET
# =====================================================================

sort_order = np.lexsort((X_train_smote[:, 0], y_train_smote))
sorted_labels = y_train_smote[sort_order]

pd.DataFrame({
    "Sorted_Position": np.arange(len(sort_order)),
    "Balanced_Model_Training_Index": sort_order,
    "Class": sorted_labels,
    "Class_Name": [CLASS_NAMES[int(v)] for v in sorted_labels],
}).to_csv(REPORT_DIR / "08_Sorted_Balanced_Model_Training_Index.csv", index=False)

print("Evaluating sorted Pauli quantum kernel matrix...")
K_pauli = pauli_kernel.evaluate(x_vec=X_train_smote)
K_pauli_sorted = K_pauli[np.ix_(sort_order, sort_order)]
pd.DataFrame(K_pauli_sorted).to_csv(
    REPORT_DIR / "09_Pauli_Sorted_Training_Kernel_Matrix.csv", index=False
)

n_unsuitable = int(np.sum(sorted_labels == 0))
fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(K_pauli_sorted, aspect="auto", interpolation="nearest", cmap="viridis")
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Quantum Kernel Similarity")
ax.set_xlabel("Sorted Balanced Model-Training Sample Index")
ax.set_ylabel("Sorted Balanced Model-Training Sample Index")
ax.set_title("PauliFeatureMap QSVM: Balanced Model-Training Kernel")
if 0 < n_unsuitable < len(sorted_labels):
    boundary_index = n_unsuitable - 0.5
    ax.axhline(boundary_index, color="white", linewidth=1.0)
    ax.axvline(boundary_index, color="white", linewidth=1.0)
fig.tight_layout()
save_figure(fig, "03_PauliFeatureMap_QSVM_Balanced_Model_Training_Kernel.png")
plt.show()
plt.close(fig)

# %%
# =====================================================================
# BLOCK 13 — ZZ QSVM KERNEL FOR BALANCED MODEL-TRAINING DATASET
# =====================================================================

print("Evaluating sorted ZZ quantum kernel matrix...")
K_zz = zz_kernel.evaluate(x_vec=X_train_smote)
K_zz_sorted = K_zz[np.ix_(sort_order, sort_order)]
pd.DataFrame(K_zz_sorted).to_csv(
    REPORT_DIR / "10_ZZ_Sorted_Training_Kernel_Matrix.csv", index=False
)

fig, ax = plt.subplots(figsize=(7.2, 6.2))
im = ax.imshow(K_zz_sorted, aspect="auto", interpolation="nearest", cmap="viridis")
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Quantum Kernel Similarity")
ax.set_xlabel("Sorted Balanced Model-Training Sample Index")
ax.set_ylabel("Sorted Balanced Model-Training Sample Index")
ax.set_title("ZZFeatureMap QSVM: Balanced Model-Training Kernel")
if 0 < n_unsuitable < len(sorted_labels):
    boundary_index = n_unsuitable - 0.5
    ax.axhline(boundary_index, color="white", linewidth=1.0)
    ax.axvline(boundary_index, color="white", linewidth=1.0)
fig.tight_layout()
save_figure(fig, "04_ZZFeatureMap_QSVM_Balanced_Model_Training_Kernel.png")
plt.show()
plt.close(fig)

# %%
# =====================================================================
# BLOCK 14 — FINAL MODEL COMPARISON
# =====================================================================

results_df = pd.DataFrame(results).sort_values(
    "Balanced_Accuracy", ascending=False
).reset_index(drop=True)
results_df.to_csv(REPORT_DIR / "11_All_Model_Metrics.csv", index=False)

print("\nFinal model comparison:")
print(results_df.round(4).to_string(index=False))

pred_df = pd.DataFrame({"Actual_Label": y_test})
for model_name, pred in model_predictions.items():
    pred_df[safe_name(model_name)] = pred
pred_df.to_csv(REPORT_DIR / "12_Test_Set_Predictions_All_Models.csv", index=False)

fig, ax = plt.subplots(figsize=(9.5, 5.8))
bars = ax.bar(
    results_df["Model"],
    results_df["Balanced_Accuracy"],
    edgecolor="black",
    linewidth=0.5,
)
ax.set_ylabel("Independent-Test Balanced Accuracy")
ax.set_xlabel("Model")
ax.set_title("Reforestation Suitability: Model Comparison")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=20)
for label in ax.get_xticklabels():
    label.set_horizontalalignment("right")
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
for bar, value in zip(bars, results_df["Balanced_Accuracy"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        min(value + 0.015, 1.02),
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )
fig.tight_layout()
save_figure(fig, "05_All_Model_Balanced_Accuracy_Comparison.png")
plt.show()
plt.close(fig)

# %%
# =====================================================================
# BLOCK 15 — GET OFFICIAL KODAGU DISTRICT BOUNDARY
# =====================================================================
# Source: India Administrative Boundaries 2024, District Boundary layer.
# The GeoJSON is cached locally after the first successful download.

BOUNDARY_QUERY_URL = (
    "https://livingatlas.esri.in/server/rest/services/"
    "IAB2024/India_Administrative_Boundaries_2024/MapServer/2/query"
)


def download_kodagu_boundary(output_path):
    candidate_where = [
        "name='Kodagu' AND state='Karnataka'",
        "name='Kodagu'",
        "censusname='Kodagu' AND state='Karnataka'",
        "lgd_districtname='Kodagu' AND state='Karnataka'",
    ]

    last_error = None

    for where_clause in candidate_where:
        try:
            response = requests.get(
                BOUNDARY_QUERY_URL,
                params={
                    "where": where_clause,
                    "outFields": "name,state,censusname,lgd_districtname",
                    "returnGeometry": "true",
                    "outSR": "4326",
                    "f": "geojson",
                },
                timeout=60,
            )
            response.raise_for_status()
            boundary_data = response.json()

            features = boundary_data.get("features", [])

            if features:
                selected = []

                for feature in features:
                    props = feature.get("properties", {}) or {}
                    state_value = str(props.get("state", "")).strip().lower()

                    if state_value == "karnataka":
                        selected.append(feature)

                if not selected:
                    selected = features

                clean_geojson = {
                    "type": "FeatureCollection",
                    "features": selected,
                }

                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(clean_geojson, f)

                print("Downloaded and cached Kodagu boundary:", output_path)

                return clean_geojson

        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        "Kodagu district boundary could not be downloaded. Internet access is "
        "required the first time this block is run. If the service is blocked, "
        f"manually save a Kodagu district GeoJSON at:\n{output_path}\n"
        f"Last download error: {last_error}"
    )


if BOUNDARY_CACHE.exists():
    with open(BOUNDARY_CACHE, "r", encoding="utf-8") as f:
        kodagu_geojson = json.load(f)

    print("Using cached Kodagu boundary:", BOUNDARY_CACHE)

else:
    kodagu_geojson = download_kodagu_boundary(BOUNDARY_CACHE)


boundary_geometries = [
    shape(feature["geometry"])
    for feature in kodagu_geojson.get("features", [])
    if feature.get("geometry") is not None
]

if not boundary_geometries:
    raise ValueError("Kodagu boundary GeoJSON contains no usable geometry.")

kodagu_boundary_wgs84 = unary_union(boundary_geometries)

if kodagu_boundary_wgs84.is_empty:
    raise ValueError("Kodagu boundary geometry is empty.")

print("Kodagu boundary loaded successfully.")


# %%
# =====================================================================
# BLOCK 16 — TRUE NON-OVERLAPPING 5-km TESSELLATION IN EPSG:32643
# =====================================================================
#
# IMPORTANT:
# These spatial prediction cells are generated independently of the old 5-km predictor
# source points. The tessellation origin is snapped to exact multiples of 5,000 m in UTM
# Zone 43N. Adjacent cells therefore share exactly the same edges.
#
# Every square is intersected with the Kodagu boundary. The clipped cells form
# a tessellation of the district: their union equals the district polygon,
# apart from negligible floating-point geometry tolerance.
# =====================================================================

forward_transformer = Transformer.from_crs(
    "EPSG:4326",
    GRID_CRS,
    always_xy=True,
)

inverse_transformer = Transformer.from_crs(
    GRID_CRS,
    "EPSG:4326",
    always_xy=True,
)

kodagu_boundary_utm = shapely_transform(
    forward_transformer.transform,
    kodagu_boundary_wgs84,
)

if kodagu_boundary_utm.is_empty:
    raise ValueError("Projected Kodagu boundary is empty.")

boundary_area_m2 = float(kodagu_boundary_utm.area)
boundary_area_km2 = boundary_area_m2 / 1e6

minx, miny, maxx, maxy = kodagu_boundary_utm.bounds

grid_x0 = math.floor(minx / GRID_CELL_SIZE_M) * GRID_CELL_SIZE_M
grid_y0 = math.floor(miny / GRID_CELL_SIZE_M) * GRID_CELL_SIZE_M
grid_x1 = math.ceil(maxx / GRID_CELL_SIZE_M) * GRID_CELL_SIZE_M
grid_y1 = math.ceil(maxy / GRID_CELL_SIZE_M) * GRID_CELL_SIZE_M

tessellation_rows = []
cell_geometries_utm = []
cell_geometries_wgs84 = []

row_id = 0

y0 = grid_y0

while y0 < grid_y1:
    x0 = grid_x0

    while x0 < grid_x1:
        square_utm = box(
            x0,
            y0,
            x0 + GRID_CELL_SIZE_M,
            y0 + GRID_CELL_SIZE_M,
        )

        clipped_utm = square_utm.intersection(kodagu_boundary_utm)

        # Ignore only genuinely empty / microscopic sliver geometries.
        if not clipped_utm.is_empty and clipped_utm.area > 1.0:
            clipped_wgs84 = shapely_transform(
                inverse_transformer.transform,
                clipped_utm,
            )

            centroid_utm = clipped_utm.centroid
            centroid_lon, centroid_lat = inverse_transformer.transform(
                centroid_utm.x,
                centroid_utm.y,
            )

            row_id += 1

            tessellation_rows.append({
                "Cell_ID": f"KDG_{row_id:04d}",
                "Grid_X_Min_m": float(x0),
                "Grid_Y_Min_m": float(y0),
                "Grid_X_Max_m": float(x0 + GRID_CELL_SIZE_M),
                "Grid_Y_Max_m": float(y0 + GRID_CELL_SIZE_M),
                "Centroid_Longitude": float(centroid_lon),
                "Centroid_Latitude": float(centroid_lat),
                "Cell_Area_km2": float(clipped_utm.area / 1e6),
            })

            cell_geometries_utm.append(clipped_utm)
            cell_geometries_wgs84.append(clipped_wgs84)

        x0 += GRID_CELL_SIZE_M

    y0 += GRID_CELL_SIZE_M


if not tessellation_rows:
    raise RuntimeError("No 5-km cells intersect the Kodagu boundary.")

grid = pd.DataFrame(tessellation_rows)

# Validate the tessellation geometrically.
grid_union_utm = unary_union(cell_geometries_utm)

sum_cell_area_m2 = float(sum(g.area for g in cell_geometries_utm))
union_area_m2 = float(grid_union_utm.area)

overlap_area_m2 = max(0.0, sum_cell_area_m2 - union_area_m2)
gap_geometry_utm = kodagu_boundary_utm.difference(grid_union_utm)
gap_area_m2 = float(gap_geometry_utm.area)

coverage_percent = (
    100.0 * union_area_m2 / boundary_area_m2
    if boundary_area_m2 > 0
    else np.nan
)

# A 0.001 km2 tolerance = 1000 m2, far below the 25 km2 nominal cell area.
geometry_tolerance_m2 = 1000.0

print("\nExact UTM tessellation validation")
print("-" * 60)
print("Kodagu area (km2):", round(boundary_area_km2, 4))
print("Number of spatial prediction cells:", len(grid))
print("Union coverage (%):", round(coverage_percent, 8))
print("Gap area (km2):", round(gap_area_m2 / 1e6, 8))
print("Overlap area (km2):", round(overlap_area_m2 / 1e6, 8))

if gap_area_m2 > geometry_tolerance_m2:
    raise RuntimeError(
        f"The generated tessellation leaves {gap_area_m2 / 1e6:.6f} km2 "
        "uncovered. Do not continue with spatial prediction."
    )

if overlap_area_m2 > geometry_tolerance_m2:
    raise RuntimeError(
        f"The generated tessellation has {overlap_area_m2 / 1e6:.6f} km2 "
        "of overlap. Do not continue with spatial prediction."
    )

# Save the exact tessellation as GeoJSON before Earth Engine sampling.
tessellation_geojson = {
    "type": "FeatureCollection",
    "features": [],
}

for row, geom in zip(tessellation_rows, cell_geometries_wgs84):
    tessellation_geojson["features"].append({
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": row,
    })

with open(EXACT_GRID_GEOJSON, "w", encoding="utf-8") as f:
    json.dump(tessellation_geojson, f)

print("Exact tessellation GeoJSON saved:", EXACT_GRID_GEOJSON)


# %%
# =====================================================================
# BLOCK 17 — LOAD LOCAL 5-km PREDICTOR CSV (NO GOOGLE EARTH ENGINE)
# =====================================================================
#
# This replaces all Earth Engine authentication and API calls.
#
# The local CSV must contain:
#   longitude, latitude, NDVI, Rainfall, Slope, Soil_pH, SOC
#
# The exact spatial prediction tessellation and the old predictor-point layout do not have exactly
# the same geometry. Therefore each exact cell receives the predictor values
# from the nearest local 5-km predictor point in EPSG:32643.
#
# This creates a complete non-overlapping local map without GEE. The transfer
# distance is saved so that the spatial approximation is transparent.
# =====================================================================


def detect_coordinate_columns(columns):
    lower_map = {
        str(column).strip().lower(): column
        for column in columns
    }

    lon_candidates = [
        "longitude",
        "lon",
        "lng",
        "x",
    ]

    lat_candidates = [
        "latitude",
        "lat",
        "y",
    ]

    lon_col = next(
        (
            lower_map[name]
            for name in lon_candidates
            if name in lower_map
        ),
        None,
    )

    lat_col = next(
        (
            lower_map[name]
            for name in lat_candidates
            if name in lower_map
        ),
        None,
    )

    if lon_col is None or lat_col is None:
        raise ValueError(
            "GRID_CSV must contain longitude/latitude columns. "
            "Accepted names include longitude/latitude, lon/lat, lng/lat."
        )

    return lon_col, lat_col


source_grid = pd.read_csv(GRID_CSV)
source_grid.columns = [
    str(column).strip()
    for column in source_grid.columns
]

missing_source_features = [
    feature
    for feature in FEATURES
    if feature not in source_grid.columns
]

if missing_source_features:
    raise ValueError(
        "Spatial-prediction predictor CSV is missing predictor columns: "
        f"{missing_source_features}"
    )

SOURCE_LON_COL, SOURCE_LAT_COL = detect_coordinate_columns(
    source_grid.columns
)

source_required = (
    FEATURES
    + [SOURCE_LON_COL, SOURCE_LAT_COL]
)

for column in source_required:
    source_grid[column] = pd.to_numeric(
        source_grid[column],
        errors="coerce",
    )

rows_before_source_clean = len(source_grid)

source_grid = (
    source_grid
    .dropna(subset=source_required)
    .copy()
    .reset_index(drop=True)
)

if source_grid.empty:
    raise RuntimeError(
        "No valid spatial-prediction predictor records remain after numeric cleaning."
    )

if not source_grid[SOURCE_LAT_COL].between(-90, 90).all():
    raise ValueError(
        "Invalid latitude values were found in the local predictor CSV."
    )

if not source_grid[SOURCE_LON_COL].between(-180, 180).all():
    raise ValueError(
        "Invalid longitude values were found in the local predictor CSV."
    )

print("\nLOCAL SPATIAL-PREDICTION PREDICTOR INPUT")
print("-" * 72)
print("Original rows:", rows_before_source_clean)
print("Usable spatial-prediction predictor records:", len(source_grid))
print("Longitude column:", SOURCE_LON_COL)
print("Latitude column:", SOURCE_LAT_COL)
print("Predictors:", FEATURES)


# ---------------------------------------------------------------------
# PROJECT SOURCE GRID POINTS TO EPSG:32643
# ---------------------------------------------------------------------

source_xy = np.asarray(
    [
        forward_transformer.transform(
            float(lon),
            float(lat),
        )
        for lon, lat in zip(
            source_grid[SOURCE_LON_COL],
            source_grid[SOURCE_LAT_COL],
        )
    ],
    dtype=np.float64,
)


# Spatial prediction cell representative locations = centroids of the clipped polygons.
target_xy = np.asarray(
    [
        [
            float(geometry.centroid.x),
            float(geometry.centroid.y),
        ]
        for geometry in cell_geometries_utm
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------
# NEAREST-NEIGHBOUR TRANSFER TO SPATIAL PREDICTION CELLS
# ---------------------------------------------------------------------

nearest_model = NearestNeighbors(
    n_neighbors=1,
    algorithm="auto",
    metric="euclidean",
)

nearest_model.fit(source_xy)

nearest_distances, nearest_indices = nearest_model.kneighbors(
    target_xy,
    return_distance=True,
)

nearest_distances = nearest_distances[:, 0]
nearest_indices = nearest_indices[:, 0]

source_selected = (
    source_grid
    .iloc[nearest_indices]
    .reset_index(drop=True)
)

if len(source_selected) != len(grid):
    raise RuntimeError(
        "Nearest-neighbour predictor transfer produced the wrong number of spatial prediction "
        "cells."
    )

for feature in FEATURES:
    grid[feature] = source_selected[feature].to_numpy(
        dtype=np.float64
    )

grid["Source_Longitude"] = (
    source_selected[SOURCE_LON_COL]
    .to_numpy(dtype=np.float64)
)

grid["Source_Latitude"] = (
    source_selected[SOURCE_LAT_COL]
    .to_numpy(dtype=np.float64)
)

grid["Source_Distance_m"] = nearest_distances

grid["Source_Grid_Row"] = nearest_indices.astype(int)


# ---------------------------------------------------------------------
# TRANSFER-DISTANCE DIAGNOSTICS
# ---------------------------------------------------------------------

distance_summary = pd.Series(
    nearest_distances,
    name="Source_Distance_m",
).describe()

distance_summary.to_csv(
    REPORT_DIR
    / "15A_Local_Grid_to_Exact_Cell_Nearest_Distance_Summary.csv"
)

far_mask = (
    grid["Source_Distance_m"]
    > MAX_NEAREST_SOURCE_DISTANCE_M
)

far_area_km2 = float(
    grid.loc[
        far_mask,
        "Cell_Area_km2",
    ].sum()
)

far_area_percent = (
    100.0 * far_area_km2 / boundary_area_km2
    if boundary_area_km2 > 0
    else np.nan
)

print("\nNearest predictor transfer to spatial prediction cells")
print("-" * 72)
print(
    "Minimum distance (m):",
    round(float(nearest_distances.min()), 2),
)
print(
    "Median distance (m):",
    round(float(np.median(nearest_distances)), 2),
)
print(
    "Maximum distance (m):",
    round(float(nearest_distances.max()), 2),
)
print(
    f"Spatial prediction cells farther than {MAX_NEAREST_SOURCE_DISTANCE_M:.0f} m:",
    int(far_mask.sum()),
)

if far_mask.any():
    warning = (
        f"WARNING: {int(far_mask.sum())} spatial prediction cells "
        f"({far_area_percent:.2f}% of Kodagu area) use a local predictor "
        f"point more than {MAX_NEAREST_SOURCE_DISTANCE_M:.0f} m away. "
        "Review the transfer-distance report before interpreting those cells."
    )

    print(warning)
    model_warnings.append(warning)


# Save exact cells with the transferred local predictor values.
grid.to_csv(
    EXACT_GRID_CSV,
    index=False,
)

print(
    "Spatial prediction cell predictor CSV saved:",
    EXACT_GRID_CSV,
)


# %%
# =====================================================================
# BLOCK 18 — SPATIAL-PREDICTION VALIDATION + TRAINING-RANGE CHECK
# =====================================================================

missing_mask = grid[FEATURES].isna().any(axis=1)

if missing_mask.any():
    missing_ids = (
        grid.loc[
            missing_mask,
            "Cell_ID",
        ]
        .astype(str)
        .tolist()
    )

    raise RuntimeError(
        "Some spatial prediction cells have missing local predictor "
        "values. The script will not drop them because that would create "
        "spatial gaps.\n"
        f"Missing cells ({len(missing_ids)}): {missing_ids[:30]}"
    )


shift_rows = []

for feature in FEATURES:
    train_min = float(train_df[feature].min())
    train_max = float(train_df[feature].max())
    grid_min = float(grid[feature].min())
    grid_max = float(grid[feature].max())

    outside = (
        (grid[feature] < train_min)
        | (grid[feature] > train_max)
    )

    outside_area_km2 = float(
        grid.loc[
            outside,
            "Cell_Area_km2",
        ].sum()
    )

    outside_area_pct = (
        100.0 * outside_area_km2 / boundary_area_km2
        if boundary_area_km2 > 0
        else np.nan
    )

    shift_rows.append({
        "Feature": feature,
        "Training_Min": train_min,
        "Training_Max": train_max,
        "Spatial_Grid_Min": grid_min,
        "Spatial_Grid_Max": grid_max,
        "Cells_Outside_Training_Range": int(outside.sum()),
        "Area_Outside_Training_Range_km2": outside_area_km2,
        "Area_Outside_Training_Range_Percent": outside_area_pct,
    })


shift_df = pd.DataFrame(shift_rows)

shift_df.to_csv(
    REPORT_DIR
    / "15_Training_vs_Local_ExactGrid_Range_Check.csv",
    index=False,
)

print("\nOriginal geospatial samples vs spatial prediction cells: predictor-range check:")
print(
    shift_df
    .round(4)
    .to_string(index=False)
)

for _, row in shift_df.iterrows():
    if row["Area_Outside_Training_Range_Percent"] > 10.0:
        warning = (
            f"WARNING: {row['Feature']} has "
            f"{row['Area_Outside_Training_Range_Percent']:.1f}% "
            "of Kodagu area outside the original-geospatial-sample predictor range. "
            "Spatial predictions may be unreliable in those cells."
        )

        print(warning)
        model_warnings.append(warning)


# Apply EXACTLY the same preprocessing fitted on the model-training subset.
X_grid = grid[FEATURES].to_numpy(
    dtype=np.float64,
)

X_grid_pca = pca.transform(
    minmax.transform(
        standardizer.transform(
            X_grid
        )
    )
)

print(
    "\nSpatial prediction cell preparation completed successfully."
)



# %%
# =====================================================================
# BLOCK 19 — PREDICT THE SAME 5-km SPATIAL PREDICTION CELLS WITH ALL FOUR MODELS
# =====================================================================

prediction_columns = {}


def predict_in_batches(model, X_values, batch_size=250):
    outputs = []

    for start in range(0, len(X_values), batch_size):
        stop = min(start + batch_size, len(X_values))

        outputs.append(
            np.asarray(
                model.predict(X_values[start:stop]),
                dtype=int,
            )
        )

    return np.concatenate(outputs)


def add_grid_prediction(
    model_name,
    model,
    output_column,
    batch_size=250,
):
    print(f"Predicting 5-km spatial prediction cells with {model_name}...")

    t0 = time.perf_counter()

    pred = predict_in_batches(
        model,
        X_grid_pca,
        batch_size=batch_size,
    )

    grid[output_column] = pred

    elapsed = time.perf_counter() - t0

    prediction_columns[model_name] = output_column

    unique, counts = np.unique(pred, return_counts=True)
    count_dict = dict(zip(unique.tolist(), counts.tolist()))

    print(
        f"  completed in {elapsed:.2f} s | "
        f"Unsuitable spatial prediction cells={count_dict.get(0, 0)}, "
        f"Suitable spatial prediction cells={count_dict.get(1, 0)}"
    )

    if len(unique) == 1:
        warning = (
            f"WARNING: {model_name} predicts only class {int(unique[0])} "
            "over all Kodagu spatial prediction cells. This is a model/data issue, "
            "not a Folium map issue."
        )

        print(warning)
        model_warnings.append(warning)


add_grid_prediction(
    linear_model_name,
    svm_linear,
    "SVM_Linear_Suitability",
)

add_grid_prediction(
    rbf_model_name,
    svm_rbf,
    "SVM_RBF_Suitability",
)

add_grid_prediction(
    pauli_model_name,
    qsvc_pauli,
    "QSVM_Pauli_Suitability",
)

add_grid_prediction(
    zz_model_name,
    qsvc_zz,
    "QSVM_ZZ_Suitability",
)

grid.to_csv(
    REPORT_DIR / "16_Kodagu_Spatial_Prediction_Cells_All_Models.csv",
    index=False,
)


# %%
# =====================================================================
# BLOCK 20 — TRUE AREA STATISTICS (km2 AND % OF KODAGU)
# =====================================================================
#
# Because the clipped tessellation is non-overlapping and covers the district,
# area percentages are computed by summing clipped polygon areas. Edge cells
# therefore receive their true smaller area rather than the same weight as a
# full 25-km2 interior cell.
# =====================================================================

area_rows = []

for model_name, pred_col in prediction_columns.items():
    suitable_mask = grid[pred_col] == 1
    unsuitable_mask = grid[pred_col] == 0

    suitable_area_km2 = float(
        grid.loc[suitable_mask, "Cell_Area_km2"].sum()
    )

    unsuitable_area_km2 = float(
        grid.loc[unsuitable_mask, "Cell_Area_km2"].sum()
    )

    classified_area_km2 = suitable_area_km2 + unsuitable_area_km2

    suitable_pct = (
        100.0 * suitable_area_km2 / boundary_area_km2
    )

    unsuitable_pct = (
        100.0 * unsuitable_area_km2 / boundary_area_km2
    )

    closure_error_km2 = abs(
        classified_area_km2 - boundary_area_km2
    )

    area_rows.append({
        "Model": model_name,
        "Kodagu_Area_km2": boundary_area_km2,
        "Suitable_Area_km2": suitable_area_km2,
        "Unsuitable_Area_km2": unsuitable_area_km2,
        "Suitable_Area_Percent": suitable_pct,
        "Unsuitable_Area_Percent": unsuitable_pct,
        "Suitable_Spatial_Prediction_Cell_Count": int(suitable_mask.sum()),
        "Unsuitable_Spatial_Prediction_Cell_Count": int(unsuitable_mask.sum()),
        "Total_Spatial_Prediction_Cell_Count": int(len(grid)),
        "Area_Closure_Error_km2": closure_error_km2,
    })


area_stats_df = pd.DataFrame(area_rows)

area_stats_df.to_csv(
    REPORT_DIR / "17_Kodagu_Reforestation_Suitability_Area_Statistics.csv",
    index=False,
)

print("\nTRUE KODAGU AREA STATISTICS")
print("=" * 100)
print(
    area_stats_df[
        [
            "Model",
            "Suitable_Area_km2",
            "Unsuitable_Area_km2",
            "Suitable_Area_Percent",
            "Unsuitable_Area_Percent",
        ]
    ].round(3).to_string(index=False)
)


# %%
# =====================================================================
# BLOCK 20A — WRITE ARCGIS-COMPATIBLE GEOTIFF SUITABILITY RASTERS
# =====================================================================
#
# Four single-band categorical GeoTIFFs are produced:
#   0   = Unsuitable
#   1   = Suitable
#   255 = NoData
#
# The prediction support is the exact 5-km spatial prediction tessellation.
# GEOTIFF_PIXEL_SIZE_M controls only how finely those polygons are
# rasterized to represent the clipped Kodagu boundary in ArcGIS.
# It does NOT increase the model's true spatial resolution.
# =====================================================================

MODEL_GEOTIFF_INFO = {
    linear_model_name: (
        "Classical_SVM_Linear",
        "SVM_Linear_Suitability",
    ),
    rbf_model_name: (
        "Classical_SVM_RBF",
        "SVM_RBF_Suitability",
    ),
    pauli_model_name: (
        "QSVM_PauliFeatureMap",
        "QSVM_Pauli_Suitability",
    ),
    zz_model_name: (
        "QSVM_ZZFeatureMap",
        "QSVM_ZZ_Suitability",
    ),
}


# Output raster covers the snapped exact-grid extent.
raster_minx = float(grid_x0)
raster_miny = float(grid_y0)
raster_maxx = float(grid_x1)
raster_maxy = float(grid_y1)

raster_width = int(
    math.ceil(
        (raster_maxx - raster_minx)
        / GEOTIFF_PIXEL_SIZE_M
    )
)

raster_height = int(
    math.ceil(
        (raster_maxy - raster_miny)
        / GEOTIFF_PIXEL_SIZE_M
    )
)

raster_transform = from_origin(
    raster_minx,
    raster_maxy,
    GEOTIFF_PIXEL_SIZE_M,
    GEOTIFF_PIXEL_SIZE_M,
)

geom_by_cell_id_utm = {
    row["Cell_ID"]: geometry
    for row, geometry in zip(
        tessellation_rows,
        cell_geometries_utm,
    )
}


def build_categorical_raster(pred_col):
    shapes = []

    for _, row in grid.iterrows():
        cell_id = row["Cell_ID"]
        geometry = geom_by_cell_id_utm[cell_id]
        class_value = int(row[pred_col])

        shapes.append(
            (
                geometry,
                class_value,
            )
        )

    return rasterize(
        shapes=shapes,
        out_shape=(
            raster_height,
            raster_width,
        ),
        transform=raster_transform,
        fill=GEOTIFF_NODATA,
        all_touched=False,
        dtype="uint8",
    )


def valid_overview_factors(width, height):
    candidates = [2, 4, 8, 16, 32]

    return [
        factor
        for factor in candidates
        if (
            width // factor >= 1
            and height // factor >= 1
        )
    ]


def write_model_geotiff(
    model_name,
    display_name,
    pred_col,
):
    raster_array = build_categorical_raster(
        pred_col
    )

    output_path = (
        GEOTIFF_DIR
        / (
            "Kodagu_"
            + display_name
            + "_Reforestation_Suitability.tif"
        )
    )

    profile = {
        "driver": "GTiff",
        "height": raster_height,
        "width": raster_width,
        "count": 1,
        "dtype": "uint8",
        "crs": GRID_CRS,
        "transform": raster_transform,
        "nodata": GEOTIFF_NODATA,
        "compress": "LZW",
        "interleave": "band",
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(
        output_path,
        "w",
        **profile,
    ) as dst:
        dst.write(
            raster_array,
            1,
        )

        dst.set_band_description(
            1,
            "Reforestation_Suitability",
        )

        # Embedded categorical colour table:
        # red = unsuitable, green = suitable, transparent = NoData.
        dst.write_colormap(
            1,
            {
                0: (215, 48, 39, 255),
                1: (35, 139, 69, 255),
                GEOTIFF_NODATA: (0, 0, 0, 0),
            },
        )

        dst.update_tags(
            Model=model_name,
            Classes="0=Unsuitable;1=Suitable;255=NoData",
            CRS=GRID_CRS,
            Prediction_Cell_Size_m=str(
                GRID_CELL_SIZE_M
            ),
            Rasterization_Pixel_Size_m=str(
                GEOTIFF_PIXEL_SIZE_M
            ),
            Spatial_Predictor_Source=(
                "Kodagu_QSVM_grid_2024_2025_5km.csv "
                "nearest-neighbour transfer"
            ),
            Note=(
                "Raster pixel size is for polygon rasterization only; "
                "model prediction support remains 5 km."
            ),
        )

        factors = valid_overview_factors(
            raster_width,
            raster_height,
        )

        if factors:
            dst.build_overviews(
                factors,
                Resampling.nearest,
            )

            dst.update_tags(
                ns="rio_overview",
                resampling="nearest",
            )

    # Re-open immediately to verify the GeoTIFF.
    with rasterio.open(output_path) as check:
        if check.count != 1:
            raise RuntimeError(
                f"GeoTIFF validation failed: {output_path}"
            )

        if check.crs is None:
            raise RuntimeError(
                f"GeoTIFF has no CRS: {output_path}"
            )

        unique_values = np.unique(
            check.read(1)
        )

    print("\nArcGIS GeoTIFF saved:")
    print(output_path)
    print("CRS:", GRID_CRS)
    print(
        "Rasterization pixel size:",
        GEOTIFF_PIXEL_SIZE_M,
        "m",
    )
    print("Values:", unique_values.tolist())

    return output_path, raster_array


geotiff_paths = {}
geotiff_arrays = {}

for model_name, (
    display_name,
    pred_col,
) in MODEL_GEOTIFF_INFO.items():

    path, array = write_model_geotiff(
        model_name,
        display_name,
        pred_col,
    )

    geotiff_paths[model_name] = path
    geotiff_arrays[model_name] = array


# ---------------------------------------------------------------------
# FOUR-BAND MODEL STACK FOR ARCGIS
# ---------------------------------------------------------------------

stack_path = (
    GEOTIFF_DIR
    / "Kodagu_Reforestation_Suitability_All_Models_4Band.tif"
)

stack_profile = {
    "driver": "GTiff",
    "height": raster_height,
    "width": raster_width,
    "count": 4,
    "dtype": "uint8",
    "crs": GRID_CRS,
    "transform": raster_transform,
    "nodata": GEOTIFF_NODATA,
    "compress": "LZW",
    "interleave": "band",
    "BIGTIFF": "IF_SAFER",
}

ordered_models = [
    (
        linear_model_name,
        "Linear_SVM",
    ),
    (
        rbf_model_name,
        "RBF_SVM",
    ),
    (
        pauli_model_name,
        "Pauli_QSVM",
    ),
    (
        zz_model_name,
        "ZZ_QSVM",
    ),
]

with rasterio.open(
    stack_path,
    "w",
    **stack_profile,
) as dst:

    for band_index, (
        model_name,
        description,
    ) in enumerate(
        ordered_models,
        start=1,
    ):
        dst.write(
            geotiff_arrays[model_name],
            band_index,
        )

        dst.set_band_description(
            band_index,
            description,
        )

    dst.update_tags(
        Classes="0=Unsuitable;1=Suitable;255=NoData",
        CRS=GRID_CRS,
        Prediction_Cell_Size_m=str(
            GRID_CELL_SIZE_M
        ),
        Rasterization_Pixel_Size_m=str(
            GEOTIFF_PIXEL_SIZE_M
        ),
    )

    factors = valid_overview_factors(
        raster_width,
        raster_height,
    )

    if factors:
        dst.build_overviews(
            factors,
            Resampling.nearest,
        )

        dst.update_tags(
            ns="rio_overview",
            resampling="nearest",
        )


with rasterio.open(stack_path) as check:
    if check.count != 4:
        raise RuntimeError(
            "Four-band model GeoTIFF validation failed."
        )

print("\nFour-band ArcGIS model stack saved:")
print(stack_path)


# ---------------------------------------------------------------------
# SAVE GEOTIFF MANIFEST
# ---------------------------------------------------------------------

geotiff_manifest = pd.DataFrame(
    [
        {
            "Model": model_name,
            "GeoTIFF": str(path),
            "CRS": GRID_CRS,
            "Spatial_Prediction_Cell_Size_m": GRID_CELL_SIZE_M,
            "Rasterization_Pixel_Size_m": GEOTIFF_PIXEL_SIZE_M,
            "Unsuitable_Value": 0,
            "Suitable_Value": 1,
            "NoData_Value": GEOTIFF_NODATA,
        }
        for model_name, path
        in geotiff_paths.items()
    ]
)

geotiff_manifest.to_csv(
    REPORT_DIR
    / "18_ArcGIS_GeoTIFF_Manifest.csv",
    index=False,
)

print(
    "\nAll ArcGIS GeoTIFF outputs are in:",
    GEOTIFF_DIR,
)



# %%
# =====================================================================
# BLOCK 21 — INTERACTIVE MAPS USING THE EXACT TESSELLATION
# =====================================================================

SUITABLE_COLOR = "#238b45"
UNSUITABLE_COLOR = "#d7301f"
BOUNDARY_COLOR = "#222222"

MODEL_MAP_INFO = {
    linear_model_name: (
        "Classical SVM - Linear",
        "SVM_Linear_Suitability",
    ),
    rbf_model_name: (
        "Classical SVM - RBF",
        "SVM_RBF_Suitability",
    ),
    pauli_model_name: (
        "QSVM - PauliFeatureMap",
        "QSVM_Pauli_Suitability",
    ),
    zz_model_name: (
        "QSVM - ZZFeatureMap",
        "QSVM_ZZ_Suitability",
    ),
}

min_lon, min_lat, max_lon, max_lat = kodagu_boundary_wgs84.bounds
kodagu_bounds = [[min_lat, min_lon], [max_lat, max_lon]]

geom_by_cell_id = {
    row["Cell_ID"]: geom
    for row, geom in zip(
        tessellation_rows,
        cell_geometries_wgs84,
    )
}

area_stats_by_model = {
    row["Model"]: row
    for _, row in area_stats_df.iterrows()
}


def add_boundary_to_map(map_object):
    folium.GeoJson(
        mapping(kodagu_boundary_wgs84),
        name="Kodagu district boundary",
        style_function=lambda feature: {
            "color": BOUNDARY_COLOR,
            "weight": 2.0,
            "fillOpacity": 0.0,
        },
    ).add_to(map_object)


def add_model_cells(
    map_object,
    display_name,
    model_name,
    pred_col,
    feature_group=None,
):
    target = (
        feature_group
        if feature_group is not None
        else map_object
    )

    for _, row in grid.iterrows():
        geom = geom_by_cell_id[row["Cell_ID"]]

        pred_value = int(row[pred_col])
        class_name = CLASS_NAMES[pred_value]

        fill_color = (
            SUITABLE_COLOR
            if pred_value == 1
            else UNSUITABLE_COLOR
        )

        properties = {
            "Cell_ID": row["Cell_ID"],
            "Model": display_name,
            "Suitability": class_name,
            "Cell_Area_km2": round(float(row["Cell_Area_km2"]), 4),
            "NDVI": round(float(row["NDVI"]), 4),
            "Rainfall_mm_year": round(float(row["Rainfall"]), 2),
            "Slope_deg": round(float(row["Slope"]), 2),
            "Soil_pH": round(float(row["Soil_pH"]), 3),
            "SOC": round(float(row["SOC"]), 3),
        }

        feature_geojson = {
            "type": "Feature",
            "geometry": mapping(geom),
            "properties": properties,
        }

        folium.GeoJson(
            feature_geojson,
            style_function=lambda feature, color=fill_color: {
                "color": "#666666",
                "weight": 0.45,
                "fillColor": color,
                "fillOpacity": 0.74,
            },
            highlight_function=lambda feature: {
                "weight": 2.0,
                "color": "#000000",
                "fillOpacity": 0.90,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    "Cell_ID",
                    "Model",
                    "Suitability",
                    "Cell_Area_km2",
                    "NDVI",
                    "Rainfall_mm_year",
                    "Slope_deg",
                    "Soil_pH",
                    "SOC",
                ],
                aliases=[
                    "Cell:",
                    "Model:",
                    "Class:",
                    "Clipped area (km2):",
                    "NDVI:",
                    "Rainfall (mm/year):",
                    "Slope (deg):",
                    "Soil pH:",
                    "SOC:",
                ],
                localize=True,
                sticky=False,
            ),
        ).add_to(target)


def add_area_legend(
    map_object,
    model_name,
    display_name,
):
    stats = area_stats_by_model[model_name]

    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 35px;
        left: 35px;
        z-index: 9999;
        background: white;
        border: 2px solid #666;
        border-radius: 6px;
        padding: 10px 12px;
        font-size: 13px;
        line-height: 1.5;
        max-width: 340px;
    ">
    <b>{display_name}</b><br>
    <b>Reforestation suitability — true area</b><br>
    <span style="display:inline-block;width:12px;height:12px;background:{SUITABLE_COLOR};margin-right:6px;"></span>
    Suitable: {stats['Suitable_Area_km2']:.2f} km&sup2;
    ({stats['Suitable_Area_Percent']:.1f}%)<br>
    <span style="display:inline-block;width:12px;height:12px;background:{UNSUITABLE_COLOR};margin-right:6px;"></span>
    Unsuitable: {stats['Unsuitable_Area_km2']:.2f} km&sup2;
    ({stats['Unsuitable_Area_Percent']:.1f}%)<br>
    <small>
    Exact non-overlapping 5-km UTM tessellation (EPSG:32643),
    clipped to Kodagu. Percentages are area-weighted.
    </small>
    </div>
    """

    map_object.get_root().html.add_child(
        folium.Element(legend_html)
    )


def create_single_model_map(
    model_name,
    display_name,
    pred_col,
    output_filename,
):
    map_object = folium.Map(
        location=[
            float(kodagu_boundary_wgs84.centroid.y),
            float(kodagu_boundary_wgs84.centroid.x),
        ],
        zoom_start=9,
        tiles="CartoDB Positron",
        control_scale=True,
        prefer_canvas=True,
    )

    Fullscreen(position="topleft").add_to(map_object)

    add_model_cells(
        map_object,
        display_name,
        model_name,
        pred_col,
    )

    add_boundary_to_map(map_object)

    add_area_legend(
        map_object,
        model_name,
        display_name,
    )

    map_object.fit_bounds(kodagu_bounds)

    output_path = OUTPUT_DIR / output_filename
    map_object.save(output_path)

    print("Saved interactive map:", output_path)

    return output_path


single_map_paths = []

for model_name, (display_name, pred_col) in MODEL_MAP_INFO.items():
    filename = (
        safe_name(display_name)
        + "_Exact_Area_Reforestation_Suitability_Map.html"
    )

    single_map_paths.append(
        create_single_model_map(
            model_name,
            display_name,
            pred_col,
            filename,
        )
    )


# %%
# =====================================================================
# BLOCK 22 — 600-DPI STATIC PUBLICATION MAPS
# =====================================================================


def geometry_to_mpl_patches(geom):
    patches = []

    if geom.geom_type == "Polygon":
        patches.append(
            MplPolygon(
                np.asarray(geom.exterior.coords),
                closed=True,
            )
        )

    elif geom.geom_type == "MultiPolygon":
        for part in geom.geoms:
            patches.extend(
                geometry_to_mpl_patches(part)
            )

    return patches


def plot_static_model_map(
    model_name,
    display_name,
    pred_col,
):
    fig, ax = plt.subplots(figsize=(7.2, 8.0))

    suitable_patches = []
    unsuitable_patches = []

    for _, row in grid.iterrows():
        geom = geom_by_cell_id[row["Cell_ID"]]
        parts = geometry_to_mpl_patches(geom)

        if int(row[pred_col]) == 1:
            suitable_patches.extend(parts)
        else:
            unsuitable_patches.extend(parts)

    if unsuitable_patches:
        ax.add_collection(
            PatchCollection(
                unsuitable_patches,
                facecolor=UNSUITABLE_COLOR,
                edgecolor="white",
                linewidth=0.25,
                alpha=0.90,
            )
        )

    if suitable_patches:
        ax.add_collection(
            PatchCollection(
                suitable_patches,
                facecolor=SUITABLE_COLOR,
                edgecolor="white",
                linewidth=0.25,
                alpha=0.90,
            )
        )

    # Draw district boundary.
    boundary_parts = geometry_to_mpl_patches(
        kodagu_boundary_wgs84
    )

    ax.add_collection(
        PatchCollection(
            boundary_parts,
            facecolor="none",
            edgecolor=BOUNDARY_COLOR,
            linewidth=1.0,
        )
    )

    minx, miny, maxx, maxy = kodagu_boundary_wgs84.bounds

    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(display_name + "\nReforestation Suitability")

    stats = area_stats_by_model[model_name]

    ax.legend(
        handles=[
            Patch(
                facecolor=SUITABLE_COLOR,
                label=(
                    f"Suitable: {stats['Suitable_Area_Percent']:.1f}% "
                    f"({stats['Suitable_Area_km2']:.1f} km²)"
                ),
            ),
            Patch(
                facecolor=UNSUITABLE_COLOR,
                label=(
                    f"Unsuitable: {stats['Unsuitable_Area_Percent']:.1f}% "
                    f"({stats['Unsuitable_Area_km2']:.1f} km²)"
                ),
            ),
        ],
        loc="lower left",
        frameon=True,
    )

    ax.grid(
        linestyle="--",
        linewidth=0.35,
        alpha=0.25,
    )

    fig.tight_layout()

    output_name = (
        "06_"
        + safe_name(display_name)
        + "_Exact_Area_Map_600dpi.png"
    )

    save_figure(
        fig,
        output_name,
    )

    plt.show()
    plt.close(fig)


for model_name, (display_name, pred_col) in MODEL_MAP_INFO.items():
    plot_static_model_map(
        model_name,
        display_name,
        pred_col,
    )


# %%
# =====================================================================
# BLOCK 23 — ONE COMPARISON MAP WITH FOUR EXACT-TESSELLATION LAYERS
# =====================================================================

best_model_name = str(
    results_df.iloc[0]["Model"]
)

comparison_map = folium.Map(
    location=[
        float(kodagu_boundary_wgs84.centroid.y),
        float(kodagu_boundary_wgs84.centroid.x),
    ],
    zoom_start=9,
    tiles="CartoDB Positron",
    control_scale=True,
    prefer_canvas=True,
)

Fullscreen(position="topleft").add_to(comparison_map)

for model_name, (display_name, pred_col) in MODEL_MAP_INFO.items():
    feature_group = folium.FeatureGroup(
        name=display_name,
        show=(model_name == best_model_name),
    )

    add_model_cells(
        comparison_map,
        display_name,
        model_name,
        pred_col,
        feature_group=feature_group,
    )

    feature_group.add_to(comparison_map)

add_boundary_to_map(comparison_map)

folium.LayerControl(
    collapsed=False,
    position="topright",
).add_to(comparison_map)

comparison_map.fit_bounds(kodagu_bounds)

comparison_note = """
<div style="
    position: fixed;
    bottom: 35px;
    left: 35px;
    z-index: 9999;
    background: white;
    border: 2px solid #666;
    border-radius: 6px;
    padding: 10px 12px;
    font-size: 13px;
    line-height: 1.45;
    max-width: 350px;
">
<b>Reforestation suitability</b><br>
<span style="display:inline-block;width:12px;height:12px;background:#238b45;margin-right:6px;"></span>
Suitable<br>
<span style="display:inline-block;width:12px;height:12px;background:#d7301f;margin-right:6px;"></span>
Unsuitable<br>
<small>
Exact non-overlapping 5-km tessellation in EPSG:32643, clipped to the
Kodagu boundary. Display one model layer at a time for a clean comparison.
Area statistics are saved separately and shown on each individual map.
</small>
</div>
"""

comparison_map.get_root().html.add_child(
    folium.Element(comparison_note)
)

comparison_map_path = (
    OUTPUT_DIR
    / "Reforestation_Suitability_All_Models_Exact_Area_Comparison_Map.html"
)

comparison_map.save(comparison_map_path)

print(
    "Saved exact-area comparison map:",
    comparison_map_path,
)

# Display in Jupyter / VS Code notebook.
comparison_map


# %%
# =====================================================================
# BLOCK 24 — WARNINGS AND FINAL SPATIAL SUMMARY
# =====================================================================

warnings_path = (
    REPORT_DIR
    / "18_Model_and_Spatial_Data_Warnings.txt"
)

with open(warnings_path, "w", encoding="utf-8") as f:
    if model_warnings:
        for warning in model_warnings:
            f.write(warning + "\n")

    else:
        f.write(
            "No single-class prediction or major "
            "training-grid range warning was detected.\n"
        )


summary_path = (
    REPORT_DIR
    / "19_Run_Summary_With_Exact_Area_Statistics.txt"
)

with open(summary_path, "w", encoding="utf-8") as f:
    f.write(
        "REFORESTATION SUITABILITY USING CLASSICAL SVM AND QSVM\n"
    )
    f.write("=" * 78 + "\n\n")

    f.write(f"Original geospatial-sample CSV: {TRAIN_CSV}\n")
    f.write(f"Kodagu boundary: {BOUNDARY_CACHE}\n")
    f.write(f"Spatial prediction cell CRS: {GRID_CRS}\n")
    f.write(f"5-km spatial-prediction predictor CSV: {GRID_CSV}\n")
    f.write(
        "Spatial prediction cell predictor assignment: nearest local 5-km predictor "
        "point to each exact clipped tessellation cell\n"
    )
    f.write(
        f"Nominal tessellation cell size: "
        f"{GRID_CELL_SIZE_M:.0f} m x "
        f"{GRID_CELL_SIZE_M:.0f} m\n"
    )
    f.write(
        f"Spatial prediction cell predictor CSV: "
        f"{EXACT_GRID_CSV}\n"
    )
    f.write(
        f"Exact tessellation GeoJSON: "
        f"{EXACT_GRID_GEOJSON}\n"
    )
    f.write(f"ArcGIS GeoTIFF folder: {GEOTIFF_DIR}\n")
    f.write(
        f"GeoTIFF rasterization pixel size: "
        f"{GEOTIFF_PIXEL_SIZE_M:.0f} m "
        "(prediction support remains 5 km)\n"
    )
    f.write(
        f"Predictors: {', '.join(FEATURES)}\n"
    )
    f.write(
        f"Target: {LABEL} "
        "(0=Unsuitable, 1=Suitable)\n"
    )
    f.write(
        f"Model-development/independent-test split: "
        f"{1-TEST_SIZE:.0%}/{TEST_SIZE:.0%}\n"
    )
    f.write(
        f"PCA components / qubits: "
        f"{N_COMPONENTS}\n"
    )
    f.write(
        f"Pauli repetitions: {PAULI_REPS}\n"
    )
    f.write(
        f"ZZ repetitions: {ZZ_REPS}\n"
    )
    f.write(
        "CV scoring: balanced_accuracy\n"
    )
    f.write(
        f"Cross-validation folds: {CV_FOLDS}\n"
    )
    f.write(
        f"Final SMOTE k_neighbors: {SMOTE_K}\n\n"
    )

    f.write("SPATIAL TESSELLATION VALIDATION\n")
    f.write("-" * 78 + "\n")
    f.write(
        f"Kodagu projected area (km2): "
        f"{boundary_area_km2:.6f}\n"
    )
    f.write(
        f"Number of spatial prediction cells: "
        f"{len(grid)}\n"
    )
    f.write(
        f"Coverage (%): "
        f"{coverage_percent:.10f}\n"
    )
    f.write(
        f"Gap area (km2): "
        f"{gap_area_m2 / 1e6:.10f}\n"
    )
    f.write(
        f"Overlap area (km2): "
        f"{overlap_area_m2 / 1e6:.10f}\n\n"
    )

    f.write("PCA explained variance:\n")
    f.write(pca_df.to_string(index=False))

    f.write("\n\nClassical SVM cross-validation:\n")
    f.write(cv_results.to_string(index=False))

    f.write("\n\nFinal model metrics:\n")
    f.write(results_df.to_string(index=False))

    f.write("\n\nTRUE SPATIAL AREA STATISTICS:\n")
    f.write(area_stats_df.to_string(index=False))

    f.write("\n\nTraining-exact-grid range check:\n")
    f.write(shift_df.to_string(index=False))

    f.write("\n\nComparison map:\n")
    f.write(str(comparison_map_path) + "\n")


print("\n" + "=" * 80)
print("EXACT-TESSELLATION SPATIAL RUN COMPLETED")
print("=" * 80)

print("Kodagu area (km2):", round(boundary_area_km2, 3))
print("Spatial prediction cells:", len(grid))
print("Gap area (km2):", round(gap_area_m2 / 1e6, 8))
print("Overlap area (km2):", round(overlap_area_m2 / 1e6, 8))
print("Figures:", FIGURE_DIR)
print("ArcGIS GeoTIFFs:", GEOTIFF_DIR)
print("Reports:", REPORT_DIR)

print("\nIndividual maps:")

for path in single_map_paths:
    print("  ", path)

print("Comparison map:", comparison_map_path)
print("Area statistics:", REPORT_DIR / "17_Kodagu_Reforestation_Suitability_Area_Statistics.csv")
print("Warnings report:", warnings_path)
print("Summary:", summary_path)

if model_warnings:
    print("\nIMPORTANT WARNINGS:")

    for warning in model_warnings:
        print("-", warning)

