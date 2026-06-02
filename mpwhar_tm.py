"""
=============================================================================
MPWHAR — Tiny-Explainable-AI Framework Using Tsetlin Machine
=============================================================================

Paper: Interpretable Feature and Sensor Selection for Wearable HAR
       Using Tsetlin Machine
Authors: Sanjana Arigela, Bethi Pardhasaradhi, Ole-Christoffer Granmo,
         Linga Reddy Cenkeramaddi
Venue: IEEE Transactions on Artificial Intelligence (TAI)

Description:
    This script implements the full two-stage Tiny-Explainable-AI pipeline
    on the MPWHAR dataset:

    Stage 1 — Probe TM:
        Train a TM (weighted_clauses=False) on all features.
        Extract per-literal frequency from the learned clause banks.
        Compute literal confidence: I_k = f_k / (C × ClB) × 100%

    Stage 2 — Threshold sweep:
        For each threshold τ in {0, 10, 20, ..., 80}:
          - Keep only literals with I_k > τ
          - Map: retained literals → binary features → original features → sensors
          - Retrain a new TM (weighted_clauses=True) on reduced feature set
          - Evaluate and save results

    Binarization settings: 3-bit, 5-bit, or 7-bit (set MAX_BITS below)

Usage:
    python src/mpwhar_tm.py

    To change bit configuration: edit MAX_BITS = 3 / 5 / 7

Output:
    results/MPWHAR_TM_{MAX_BITS}bit/
        initial_literal_frequency.csv
        threshold_comparison.csv
        threshold_{τ}/
            selected_features.csv
            selected_sensors.csv
            confusion_matrix.csv
            classification_report.csv
            summary.json
=============================================================================
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, precision_score,
                             recall_score, f1_score)
from tmu.models.classification.vanilla_classifier import TMClassifier
from tmu.preprocessing.standard_binarizer.binarizer import StandardBinarizer

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION — Edit these as needed
# =============================================================================

DATASET_CSV = "MPWHAR_shuffle.csv"   # path to the dataset CSV
LABEL_COL   = "label"                # column name for activity labels
DROP_COLS   = ["subject"]            # columns to drop before training

MAX_BITS    = 7      # binarization bits: 3, 5, or 7
TM_CLAUSES  = 100    # number of TM clauses per class
TM_T        = 75     # TM threshold parameter T
TM_S        = 3.0    # TM specificity parameter s
TM_EPOCHS   = 50     # training epochs
SEED        = 42

# Threshold schedule: τ swept from 0% to 80%
# τ=0 → all literals retained (full feature baseline)
# τ=80 → only the most frequently appearing literals are retained
THRESHOLDS = [0, 10, 20, 30, 40, 50, 60, 70, 80]

# Sensor-to-feature mapping for MPWHAR
# Each sensor contributes 3 features (X, Y, Z rotation)
# Sensor index (0-based) → sensor name
SENSOR_MAP = {
    0:  "Root",
    1:  "Hip",
    2:  "Chest",
    3:  "Neck",
    4:  "Left Shoulder",
    5:  "Left Elbow",
    6:  "Left Wrist",
    7:  "Right Shoulder",
    8:  "Right Elbow",
    9:  "Right Wrist",
    10: "Left Hip",
    11: "Left Knee",
    12: "Left Ankle",
    13: "Right Hip",
    14: "Right Knee",
}
FEATURES_PER_SENSOR = 3   # X, Y, Z rotation per sensor

BASE_OUT_DIR = "results/MPWHAR_TM_%dbit" % MAX_BITS
os.makedirs(BASE_OUT_DIR, exist_ok=True)

print("=" * 70)
print("TINY-EXPLAINABLE-AI — MPWHAR DATASET  |  %d-BIT TM" % MAX_BITS)
print("=" * 70)

# =============================================================================
# STEP 1 — LOAD DATASET
# =============================================================================
print("\n[1] Loading dataset: %s" % DATASET_CSV)

df = pd.read_csv(DATASET_CSV)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
for c in DROP_COLS:
    if c in df.columns:
        df = df.drop(columns=[c])

all_feature_cols = [c for c in df.columns if c != LABEL_COL]
X_all = df[all_feature_cols].values
y_all = df[LABEL_COL].values.astype(np.uint32)

n_features   = len(all_feature_cols)
class_labels = sorted(np.unique(y_all).tolist())
n_classes    = len(class_labels)

print("  Features : %d" % n_features)
print("  Classes  : %d  %s" % (n_classes, str(class_labels)))
print("  Samples  : %s" % format(len(X_all), ','))

# =============================================================================
# STEP 2 — TRAIN / TEST SPLIT
# =============================================================================
print("\n[2] Splitting 80/20 (stratified, seed=%d)" % SEED)

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=SEED, stratify=y_all
)
y_train = y_train.astype(np.uint32)
y_test  = y_test.astype(np.uint32)

print("  Train : %s   Test : %s" % (
    format(len(X_train), ','), format(len(X_test), ',')))

# =============================================================================
# STEP 3 — STAGE 1: PROBE TM (literal confidence extraction)
# =============================================================================
print("\n[3] Stage 1 — Training Probe TM (%d-bit, weighted=False) ..." % MAX_BITS)

# Binarize all features using StandardBinarizer with MAX_BITS per feature
# This converts each real-valued feature into MAX_BITS binary threshold comparisons
binarizer_probe = StandardBinarizer(max_bits_per_feature=MAX_BITS)
X_train_bin     = binarizer_probe.fit_transform(X_train).astype(np.uint32)
X_test_bin      = binarizer_probe.transform(X_test).astype(np.uint32)

n_bin_features = X_train_bin.shape[1]     # MAX_BITS × n_features
n_literals     = n_bin_features * 2        # positive + negated literals

print("  Binary features : %d  (%d orig × %d bits)" % (
    n_bin_features, n_features, MAX_BITS))
print("  Total literals  : %d  (positive + negated)" % n_literals)

# Train the probe TM with weighted_clauses=False so that each clause
# contributes exactly once to the literal frequency count (unbiased counting)
tm_probe = TMClassifier(
    number_of_clauses=TM_CLAUSES,
    T=TM_T, s=TM_S,
    platform="CPU",
    weighted_clauses=False    # IMPORTANT: False for unbiased literal frequency
)
tm_probe.fit(X_train_bin, y_train, epochs=TM_EPOCHS)

y_pred_probe = tm_probe.predict(X_test_bin)
acc_probe    = accuracy_score(y_test, y_pred_probe) * 100
print("  Probe TM test accuracy: %.2f%%" % acc_probe)

# =============================================================================
# STEP 4 — EXTRACT LITERAL CONFIDENCE
# =============================================================================
print("\n[4] Extracting literal confidence scores ...")

# For each class, query the ClauseBank to get how many clauses include each literal
# f_k = total count across all classes and all clauses
literal_freq = np.zeros((n_classes, n_literals), dtype=np.uint32)
for ci in range(n_classes):
    active            = np.ones(TM_CLAUSES, dtype=np.uint32)
    literal_freq[ci]  = tm_probe.clause_banks[ci].calculate_literal_clause_frequency(active)

# Sum across all classes → overall frequency per literal
overall_freq = literal_freq.sum(axis=0)

# Normalize: I_k = f_k / (n_classes × n_clauses) × 100%
# This gives a percentage between 0 and 100:
#   0%   → literal never appears in any clause
#   100% → literal appears in every clause of every class
f_max           = n_classes * TM_CLAUSES
literal_conf    = (overall_freq / f_max * 100.0).round(2)

print("  Max literal confidence : %.2f%%" % literal_conf.max())
print("  Min literal confidence : %.2f%%" % literal_conf.min())
print("  Mean literal confidence: %.2f%%" % literal_conf.mean())

# Build a DataFrame with readable literal names and confidence scores
literal_records = []
for li in range(n_literals):
    bin_feat_idx  = li // 2                  # which binary feature
    orig_feat_idx = bin_feat_idx // MAX_BITS  # which original feature
    bit_idx       = bin_feat_idx % MAX_BITS   # which bit of that feature
    polarity      = "pos" if li % 2 == 0 else "neg"

    feat_name = all_feature_cols[orig_feat_idx] if orig_feat_idx < n_features else "?"
    literal_records.append({
        "Literal_Index"    : li,
        "Binary_Feat_Index": bin_feat_idx,
        "Orig_Feat_Index"  : orig_feat_idx,
        "Feature_Name"     : feat_name,
        "Bit_Index"        : bit_idx,
        "Polarity"         : polarity,
        "Frequency"        : int(overall_freq[li]),
        "Confidence_%"     : float(literal_conf[li]),
    })

df_literals = pd.DataFrame(literal_records).sort_values(
    "Confidence_%", ascending=False).reset_index(drop=True)

lit_freq_csv = os.path.join(BASE_OUT_DIR, "initial_literal_frequency.csv")
df_literals.to_csv(lit_freq_csv, index=False)
print("  Saved: %s" % lit_freq_csv)

# =============================================================================
# STEP 5 — STAGE 2: THRESHOLD SWEEP
# =============================================================================
print("\n[5] Stage 2 — Threshold sweep over τ = %s" % str(THRESHOLDS))

results_summary = []   # will hold one row per threshold for final comparison table

for tau in THRESHOLDS:
    print("\n" + "=" * 60)
    print("  τ = %d%%" % tau)
    print("=" * 60)

    out_dir = os.path.join(BASE_OUT_DIR, "threshold_%d" % tau)
    os.makedirs(out_dir, exist_ok=True)

    # ── Select literals above the threshold ───────────────────────────────
    # τ=0 means keep ALL literals (full feature baseline)
    if tau == 0:
        sel_literals = df_literals
    else:
        sel_literals = df_literals[df_literals["Confidence_%"] > tau]

    n_sel_literals = len(sel_literals)
    print("  Literals retained : %d / %d  (%.1f%% kept)" % (
        n_sel_literals, n_literals,
        n_sel_literals / n_literals * 100))

    if n_sel_literals == 0:
        print("  No literals above threshold. Skipping.")
        results_summary.append({
            "tau": tau, "n_literals": 0, "n_features": 0,
            "n_sensors": 0, "train_acc": 0, "test_acc": 0,
            "note": "no literals above threshold"
        })
        continue

    # ── Hierarchical mapping: literals → binary features → features → sensors
    # Step 1: literals → binary features (both positive and negated map to same bin feat)
    sel_bin_feats = sorted({int(li) // 2 for li in sel_literals["Literal_Index"]})

    # Step 2: binary features → original features
    sel_orig_feats = sorted({bf // MAX_BITS for bf in sel_bin_feats})
    n_sel_feats    = len(sel_orig_feats)

    # Step 3: original features → sensors
    # A sensor is retained if at least one of its features survived thresholding
    sel_sensor_ids = sorted({fi // FEATURES_PER_SENSOR for fi in sel_orig_feats})
    n_sel_sensors  = len(sel_sensor_ids)

    sel_feat_names   = [all_feature_cols[i] for i in sel_orig_feats]
    sel_sensor_names = [SENSOR_MAP.get(si, "Sensor_%d" % si) for si in sel_sensor_ids]

    red_feat   = (1 - n_sel_feats   / n_features) * 100
    red_sensor = (1 - n_sel_sensors / len(SENSOR_MAP)) * 100

    print("  Features retained : %d / %d  (%.1f%% reduction)" % (
        n_sel_feats, n_features, red_feat))
    print("  Sensors  retained : %d / %d  (%.1f%% reduction)" % (
        n_sel_sensors, len(SENSOR_MAP), red_sensor))
    print("  Retained sensors  : %s" % str(sel_sensor_names))

    # Save selected features and sensors
    pd.DataFrame({"Feature_Index": sel_orig_feats,
                  "Feature_Name":  sel_feat_names}
                 ).to_csv(os.path.join(out_dir, "selected_features.csv"), index=False)

    pd.DataFrame({"Sensor_Index": sel_sensor_ids,
                  "Sensor_Name":  sel_sensor_names}
                 ).to_csv(os.path.join(out_dir, "selected_sensors.csv"), index=False)

    # ── Build reduced dataset and binarize ────────────────────────────────
    X_train_sel = X_train[:, sel_orig_feats]
    X_test_sel  = X_test[:,  sel_orig_feats]

    binarizer_sel   = StandardBinarizer(max_bits_per_feature=MAX_BITS)
    X_train_sel_bin = binarizer_sel.fit_transform(X_train_sel).astype(np.uint32)
    X_test_sel_bin  = binarizer_sel.transform(X_test_sel).astype(np.uint32)

    # ── Train classification TM on reduced feature set ────────────────────
    # Note: we use weighted_clauses=True here for better accuracy on the
    # reduced representation (different from the probe TM)
    print("  Training classification TM (weighted=True) ...")
    tm_cls = TMClassifier(
        number_of_clauses=TM_CLAUSES,
        T=TM_T, s=TM_S,
        platform="CPU",
        weighted_clauses=True
    )
    tm_cls.fit(X_train_sel_bin, y_train, epochs=TM_EPOCHS)

    # ── Evaluate ──────────────────────────────────────────────────────────
    y_pred_train = tm_cls.predict(X_train_sel_bin)
    y_pred_test  = tm_cls.predict(X_test_sel_bin)

    train_acc = accuracy_score(y_train, y_pred_train) * 100
    test_acc  = accuracy_score(y_test,  y_pred_test)  * 100
    test_f1   = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)

    print("  Train Accuracy : %.2f%%" % train_acc)
    print("  Test  Accuracy : %.2f%%" % test_acc)
    print("  Test  F1       : %.4f"   % test_f1)

    # ── Save confusion matrix ─────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred_test, labels=class_labels)
    pd.DataFrame(
        cm,
        index  =["True_%d"  % c for c in class_labels],
        columns=["Pred_%d" % c for c in class_labels]
    ).to_csv(os.path.join(out_dir, "confusion_matrix.csv"))

    # ── Save classification report ────────────────────────────────────────
    pd.DataFrame(
        classification_report(y_test, y_pred_test,
                              labels=class_labels,
                              output_dict=True)
    ).transpose().to_csv(os.path.join(out_dir, "classification_report.csv"))

    # ── Save JSON summary ─────────────────────────────────────────────────
    summary = {
        "tau"                  : tau,
        "max_bits"             : MAX_BITS,
        "n_literals_retained"  : n_sel_literals,
        "n_features_retained"  : n_sel_feats,
        "n_sensors_retained"   : n_sel_sensors,
        "feature_reduction_%"  : round(red_feat, 2),
        "sensor_reduction_%"   : round(red_sensor, 2),
        "selected_features"    : sel_feat_names,
        "selected_sensors"     : sel_sensor_names,
        "train_accuracy_%"     : round(train_acc, 2),
        "test_accuracy_%"      : round(test_acc, 2),
        "test_f1_weighted"     : round(test_f1, 4),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ── Collect for comparison table ──────────────────────────────────────
    results_summary.append({
        "tau_%"             : tau,
        "literals_retained" : n_sel_literals,
        "literal_red_%"     : round((1 - n_sel_literals / n_literals) * 100, 1),
        "features_retained" : n_sel_feats,
        "feature_red_%"     : round(red_feat, 1),
        "sensors_retained"  : n_sel_sensors,
        "sensor_red_%"      : round(red_sensor, 1),
        "train_accuracy_%"  : round(train_acc, 2),
        "test_accuracy_%"   : round(test_acc, 2),
        "test_f1"           : round(test_f1, 4),
    })

# =============================================================================
# STEP 6 — SAVE COMPARISON TABLE
# =============================================================================
print("\n[6] Saving threshold comparison table ...")

df_comp = pd.DataFrame(results_summary)
comp_csv = os.path.join(BASE_OUT_DIR, "threshold_comparison.csv")
df_comp.to_csv(comp_csv, index=False)

print("\n" + df_comp.to_string(index=False))
print("\n  Saved: %s" % comp_csv)

# =============================================================================
# STEP 7 — PLOT: Accuracy vs Threshold
# =============================================================================
print("\n[7] Generating accuracy vs threshold plot ...")

valid = df_comp[df_comp["test_accuracy_%"] > 0]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(valid["tau_%"], valid["test_accuracy_%"],  '-o',
        color='#1f77b4', linewidth=2, markersize=7, label='Test Accuracy')
ax.plot(valid["tau_%"], valid["train_accuracy_%"], '-s',
        color='#ff7f0e', linewidth=2, markersize=7, label='Train Accuracy')
ax.set_xlabel("Literal Confidence Threshold τ (%)", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_title("MPWHAR — %d-bit TM: Accuracy vs Threshold" % MAX_BITS, fontsize=12)
ax.set_xticks(THRESHOLDS)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plot_path = os.path.join(BASE_OUT_DIR, "accuracy_vs_threshold.png")
plt.savefig(plot_path, dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: %s" % plot_path)

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("DONE — MPWHAR %d-BIT TM" % MAX_BITS)
print("=" * 70)
print("  Results saved to: %s/" % BASE_OUT_DIR)
print("  Thresholds run  : %s" % str(THRESHOLDS))

peak_row = df_comp.loc[df_comp["test_accuracy_%"].idxmax()]
print("\n  Peak accuracy   : %.2f%%  at τ=%d%%" % (
    peak_row["test_accuracy_%"], peak_row["tau_%"]))

# Find -1% and -2% operating points
peak_acc = peak_row["test_accuracy_%"]
m1_rows  = df_comp[df_comp["test_accuracy_%"] >= peak_acc - 1.0]
m2_rows  = df_comp[df_comp["test_accuracy_%"] >= peak_acc - 2.0]

if len(m1_rows) > 1:
    m1 = m1_rows.iloc[-2]    # highest tau still within 1%
    print("  -1%% drop point : acc=%.2f%%  τ=%d%%  feat=%d  sensors=%d" % (
        m1["test_accuracy_%"], m1["tau_%"],
        m1["features_retained"], m1["sensors_retained"]))

if len(m2_rows) > 1:
    m2 = m2_rows.iloc[-2]
    print("  -2%% drop point : acc=%.2f%%  τ=%d%%  feat=%d  sensors=%d" % (
        m2["test_accuracy_%"], m2["tau_%"],
        m2["features_retained"], m2["sensors_retained"]))

print("=" * 70)
