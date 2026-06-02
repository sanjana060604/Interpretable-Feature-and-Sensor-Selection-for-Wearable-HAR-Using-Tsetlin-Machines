"""
=============================================================================
MULTI-DATASET — Tiny-Explainable-AI Framework Using Tsetlin Machine
=============================================================================

Paper: Interpretable Feature and Sensor Selection for Wearable HAR
       Using Tsetlin Machine
Authors: Sanjana Arigela, Bethi Pardhasaradhi, Ole-Christoffer Granmo,
         Linga Reddy Cenkeramaddi
Venue: IEEE Transactions on Artificial Intelligence (TAI)

Description:
    This script runs the same Tiny-Explainable-AI pipeline (from mpwhar_tm.py)
    across all supported HAR benchmark datasets:
        - MPJAHAD
        - PAMAP2
        - MHEALTH
        - HARTH (UCI-HAR)
        - Body Position

    For each dataset:
      - Runs all three binarization settings: 3-bit, 5-bit, 7-bit
      - Sweeps threshold τ from 0% to 80%
      - Saves per-dataset, per-bit results to results/{DATASET}_TM_{bits}bit/

    The only change between datasets is the CSV file path, the label column
    name, and any preprocessing steps specific to that dataset (e.g. removing
    class 0 in PAMAP2, dropping subject/timestamp columns).

Usage:
    python src/multi_dataset_tm.py

    To run a specific dataset only, set the ENABLE flag to False for others
    in DATASET_CONFIGS below.

Notes on preprocessing:
    - PAMAP2: rows with activityID=0 (transition) are removed before training
    - All datasets: subject/timestamp columns dropped if present
    - No normalization applied (TM uses binarization, not raw values)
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
                             classification_report, f1_score)
from tmu.models.classification.vanilla_classifier import TMClassifier
from tmu.preprocessing.standard_binarizer.binarizer import StandardBinarizer

warnings.filterwarnings("ignore")

# =============================================================================
# DATASET CONFIGURATIONS
# Each entry defines everything needed to load and run a dataset.
# Set ENABLE=False to skip a dataset without deleting its config.
# =============================================================================

DATASET_CONFIGS = {

    "MPJAHAD": {
        "enable"     : True,
        "csv"        : "MPJAHAD_shuffle.csv",
        "label_col"  : "label",
        "drop_cols"  : ["subject"],
        "remove_label": None,           # no class removal needed
        "n_classes_expected": 7,
        "description": "Multi-Position Joint Angle HAR Dataset. 14 IMU sensors, "
                       "34 joint angle features, 7 activity classes.",
    },

    "PAMAP2": {
        "enable"     : True,
        "csv"        : "PAMAP_data_shuffled.csv",
        "label_col"  : "activityID",
        "drop_cols"  : ["subject_id", "timestamp"],
        "remove_label": 0,              # remove transient/null class
        "n_classes_expected": 12,
        "description": "Physical Activity Monitoring dataset. 3 IMU + heart rate, "
                       "40 features, 12 activity classes. Class 0 (transition) removed.",
    },

    "MHEALTH": {
        "enable"     : True,
        "csv"        : "MHEALTH_shuffle.csv",
        "label_col"  : "label",
        "drop_cols"  : ["subject"],
        "remove_label": 0,              # class 0 = no activity, removed
        "n_classes_expected": 12,
        "description": "Mobile Health dataset. 3 IMU sensors (chest, wrist, ankle), "
                       "23 features, 12 activity classes.",
    },

    "HARTH": {
        "enable"     : True,
        "csv"        : "HARTH_shuffle.csv",
        "label_col"  : "label",
        "drop_cols"  : ["subject", "timestamp", "index"],
        "remove_label": None,
        "n_classes_expected": 12,
        "description": "Human Activity Recognition Trondheim dataset. "
                       "2 accelerometers (thigh + lower back), 6 features, 12 activity classes.",
    },

    "BODYPOS": {
        "enable"     : True,
        "csv"        : "BODYPOS_shuffle.csv",
        "label_col"  : "label",
        "drop_cols"  : [],
        "remove_label": None,
        "n_classes_expected": 5,
        "description": "Body Position dataset. 1 accelerometer, "
                       "3 features (Ax, Ay, Az), 5 body position classes.",
    },
}

# =============================================================================
# TM HYPERPARAMETERS (same across all datasets)
# =============================================================================

ALL_BITS    = [3, 5, 7]   # binarization settings to run for each dataset
TM_CLAUSES  = 100
TM_T        = 75
TM_S        = 3.0
TM_EPOCHS   = 50
SEED        = 42
THRESHOLDS  = [0, 10, 20, 30, 40, 50, 60, 70, 80]

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_dataset(cfg):
    """Load, clean and return X, y, feature_col_names for a dataset config."""
    print("  Loading: %s" % cfg["csv"])
    df = pd.read_csv(cfg["csv"])
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Drop metadata columns (subject ID, timestamps, etc.)
    for c in cfg["drop_cols"]:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Remove null/transient class if specified (e.g. PAMAP2 class 0)
    if cfg["remove_label"] is not None:
        before = len(df)
        df = df[df[cfg["label_col"]] != cfg["remove_label"]].reset_index(drop=True)
        print("  Removed %d rows with label=%s" % (
            before - len(df), str(cfg["remove_label"])))

    # Drop any remaining NaN rows
    df = df.dropna().reset_index(drop=True)

    feature_cols = [c for c in df.columns if c != cfg["label_col"]]
    X = df[feature_cols].values.astype(np.float32)
    y = df[cfg["label_col"]].values.astype(np.uint32)

    return X, y, feature_cols


def run_probe_tm(X_train, y_train, X_test, y_test,
                 max_bits, n_clauses, T, s, epochs):
    """
    Stage 1: Train a probe TM (weighted=False) on full features,
    extract and return per-literal confidence scores (0–100%).
    """
    binarizer   = StandardBinarizer(max_bits_per_feature=max_bits)
    Xtr_bin     = binarizer.fit_transform(X_train).astype(np.uint32)
    Xte_bin     = binarizer.transform(X_test).astype(np.uint32)

    n_bin_feats = Xtr_bin.shape[1]
    n_literals  = n_bin_feats * 2
    n_classes   = len(np.unique(y_train))

    # Train probe TM — weighted_clauses=False gives unbiased literal counts
    tm = TMClassifier(number_of_clauses=n_clauses, T=T, s=s,
                      platform="CPU", weighted_clauses=False)
    tm.fit(Xtr_bin, y_train, epochs=epochs)

    probe_acc = accuracy_score(y_test, tm.predict(Xte_bin)) * 100

    # Extract literal frequency from each class ClauseBank
    lit_freq = np.zeros((n_classes, n_literals), dtype=np.uint32)
    for ci in range(n_classes):
        active      = np.ones(n_clauses, dtype=np.uint32)
        lit_freq[ci] = tm.clause_banks[ci].calculate_literal_clause_frequency(active)

    overall_freq  = lit_freq.sum(axis=0)
    f_max         = n_classes * n_clauses
    literal_conf  = (overall_freq / f_max * 100.0)

    return literal_conf, probe_acc, binarizer, Xtr_bin, Xte_bin


def run_threshold(tau, literal_conf, X_train, X_test, y_train, y_test,
                  feature_cols, max_bits, n_clauses, T, s, epochs, class_labels):
    """
    Stage 2: For a given threshold τ, select literals, map to features,
    train classification TM, evaluate and return result dict.
    """
    n_literals  = len(literal_conf)
    n_features  = len(feature_cols)

    # Select literals above the threshold
    sel_lit_idx = np.where(literal_conf > tau)[0] if tau > 0 \
                  else np.arange(n_literals)

    if len(sel_lit_idx) == 0:
        return None

    # Hierarchical mapping: literals → binary features → original features
    sel_bin  = sorted({int(li) // 2 for li in sel_lit_idx})
    sel_orig = sorted({bf // max_bits for bf in sel_bin})

    sel_feat_names = [feature_cols[i] for i in sel_orig]

    # Build reduced dataset
    X_train_sel = X_train[:, sel_orig]
    X_test_sel  = X_test[:,  sel_orig]

    binarizer  = StandardBinarizer(max_bits_per_feature=max_bits)
    Xtr_bin    = binarizer.fit_transform(X_train_sel).astype(np.uint32)
    Xte_bin    = binarizer.transform(X_test_sel).astype(np.uint32)

    # Train classification TM on reduced features
    tm = TMClassifier(number_of_clauses=n_clauses, T=T, s=s,
                      platform="CPU", weighted_clauses=True)
    tm.fit(Xtr_bin, y_train, epochs=epochs)

    y_pred_tr  = tm.predict(Xtr_bin)
    y_pred_te  = tm.predict(Xte_bin)
    train_acc  = accuracy_score(y_train, y_pred_tr) * 100
    test_acc   = accuracy_score(y_test,  y_pred_te) * 100
    test_f1    = f1_score(y_test, y_pred_te, average='weighted', zero_division=0)

    cm  = confusion_matrix(y_test, y_pred_te, labels=class_labels)
    clf = classification_report(y_test, y_pred_te, labels=class_labels,
                                output_dict=True)

    lit_red  = round((1 - len(sel_lit_idx) / n_literals) * 100, 1)
    feat_red = round((1 - len(sel_orig)    / n_features) * 100, 1)

    return {
        "tau_%"             : tau,
        "literals_retained" : len(sel_lit_idx),
        "literal_red_%"     : lit_red,
        "features_retained" : len(sel_orig),
        "feature_red_%"     : feat_red,
        "train_acc_%"       : round(train_acc, 2),
        "test_acc_%"        : round(test_acc, 2),
        "test_f1"           : round(test_f1, 4),
        "selected_features" : sel_feat_names,
        "y_pred_test"       : y_pred_te,
        "confusion_matrix"  : cm,
        "classification_report": clf,
    }


# =============================================================================
# MAIN LOOP — iterate over datasets and bit settings
# =============================================================================

all_dataset_results = {}    # stores summary across all datasets for final table

for dataset_name, cfg in DATASET_CONFIGS.items():
    if not cfg["enable"]:
        print("\n[SKIP] %s (disabled)" % dataset_name)
        continue

    print("\n" + "=" * 70)
    print("DATASET: %s" % dataset_name)
    print(cfg["description"])
    print("=" * 70)

    # Load dataset
    try:
        X, y, feature_cols = load_dataset(cfg)
    except FileNotFoundError:
        print("  CSV not found: %s — skipping." % cfg["csv"])
        continue

    n_features   = len(feature_cols)
    class_labels = sorted(np.unique(y).tolist())
    n_classes    = len(class_labels)

    print("  Features : %d  |  Classes : %d  |  Samples : %s" % (
        n_features, n_classes, format(len(X), ',')))

    # 80/20 stratified split — same split used for all bit settings
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    y_train = y_train.astype(np.uint32)
    y_test  = y_test.astype(np.uint32)

    dataset_bit_results = {}

    for max_bits in ALL_BITS:
        print("\n  --- %d-bit ---" % max_bits)

        out_dir = os.path.join("results", "%s_TM_%dbit" % (dataset_name, max_bits))
        os.makedirs(out_dir, exist_ok=True)

        # Stage 1: Probe TM
        print("  Stage 1: Probe TM ...")
        literal_conf, probe_acc, _, _, _ = run_probe_tm(
            X_train, y_train, X_test, y_test,
            max_bits, TM_CLAUSES, TM_T, TM_S, TM_EPOCHS
        )
        print("  Probe TM accuracy: %.2f%%" % probe_acc)

        # Save literal confidence
        n_bin = n_features * max_bits
        n_lit = n_bin * 2
        lit_records = []
        for li in range(n_lit):
            bf   = li // 2
            orig = bf // max_bits
            bit  = bf % max_bits
            pol  = "pos" if li % 2 == 0 else "neg"
            fname = feature_cols[orig] if orig < n_features else "?"
            lit_records.append({
                "Literal_Index": li, "Feature_Name": fname,
                "Bit_Index": bit, "Polarity": pol,
                "Confidence_%": round(float(literal_conf[li]), 2),
            })
        pd.DataFrame(lit_records).sort_values(
            "Confidence_%", ascending=False
        ).to_csv(os.path.join(out_dir, "literal_confidence.csv"), index=False)

        # Stage 2: Threshold sweep
        print("  Stage 2: Threshold sweep ...")
        sweep_results = []

        for tau in THRESHOLDS:
            result = run_threshold(
                tau, literal_conf, X_train, X_test, y_train, y_test,
                feature_cols, max_bits, TM_CLAUSES, TM_T, TM_S, TM_EPOCHS,
                class_labels
            )

            if result is None:
                print("  τ=%d%%: no literals — skip" % tau)
                continue

            print("  τ=%d%%: feat=%d  acc=%.2f%%" % (
                tau, result["features_retained"], result["test_acc_%"]))

            # Save per-threshold outputs
            tau_dir = os.path.join(out_dir, "threshold_%d" % tau)
            os.makedirs(tau_dir, exist_ok=True)

            pd.DataFrame({
                "Feature_Name": result["selected_features"]
            }).to_csv(os.path.join(tau_dir, "selected_features.csv"), index=False)

            pd.DataFrame(
                result["confusion_matrix"],
                index  =["True_%d"  % c for c in class_labels],
                columns=["Pred_%d" % c for c in class_labels]
            ).to_csv(os.path.join(tau_dir, "confusion_matrix.csv"))

            pd.DataFrame(
                result["classification_report"]
            ).transpose().to_csv(os.path.join(tau_dir, "classification_report.csv"))

            summary_out = {k: v for k, v in result.items()
                           if k not in ["y_pred_test", "confusion_matrix",
                                        "classification_report"]}
            with open(os.path.join(tau_dir, "summary.json"), "w") as f:
                json.dump(summary_out, f, indent=2)

            sweep_results.append({k: v for k, v in result.items()
                                  if k not in ["y_pred_test", "confusion_matrix",
                                               "classification_report",
                                               "selected_features"]})

        # Save comparison table for this dataset + bit config
        df_sweep = pd.DataFrame(sweep_results)
        df_sweep.to_csv(os.path.join(out_dir, "threshold_comparison.csv"), index=False)

        # Plot accuracy vs threshold
        if len(df_sweep) > 0:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(df_sweep["tau_%"], df_sweep["test_acc_%"],  '-o',
                    color='#1f77b4', lw=2, ms=7, label='Test')
            ax.plot(df_sweep["tau_%"], df_sweep["train_acc_%"], '-s',
                    color='#ff7f0e', lw=2, ms=7, label='Train')
            ax.set_xlabel("Threshold τ (%)", fontsize=12)
            ax.set_ylabel("Accuracy (%)", fontsize=12)
            ax.set_title("%s — %d-bit TM" % (dataset_name, max_bits), fontsize=12)
            ax.set_xticks(THRESHOLDS)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "accuracy_vs_threshold.png"),
                        dpi=200, bbox_inches='tight')
            plt.close()

        dataset_bit_results[max_bits] = df_sweep
        print("  Saved: %s/" % out_dir)

    all_dataset_results[dataset_name] = dataset_bit_results

# =============================================================================
# FINAL CROSS-DATASET SUMMARY TABLE
# =============================================================================
print("\n" + "=" * 70)
print("CROSS-DATASET SUMMARY (Peak Test Accuracy per bits configuration)")
print("=" * 70)
print("\n  %-12s  %8s  %8s  %8s" % ("Dataset", "3-bit", "5-bit", "7-bit"))
print("  " + "-" * 45)

for ds_name, bit_results in all_dataset_results.items():
    row = "  %-12s" % ds_name
    for b in ALL_BITS:
        if b in bit_results and len(bit_results[b]) > 0:
            peak = bit_results[b]["test_acc_%"].max()
            row += "  %7.2f%%" % peak
        else:
            row += "  %8s" % "N/A"
    print(row)

print("\n  Results saved in: results/")
print("=" * 70)
