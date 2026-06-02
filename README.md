# Tiny-Explainable-AI for Wearable HAR Using Tsetlin Machine

## What this is about

When wearable sensors are deployed for human activity recognition, models are often trained using all available sensors and features. This creates a problem because many of those sensors are redundant — not all of them contribute meaningfully to the classification decision. More importantly, existing methods either achieve high accuracy but cannot explain which sensors matter, or they use posthoc tools like SHAP that are expensive and only explain decisions after the fact.

To solve this, we proposed a Tiny-Explainable-AI framework using the Tsetlin Machine. The core idea is to use the TM's own internal clause structure to measure how important each feature is — without any external explanation tool. Features that appear frequently in the learned clause rules are considered important. Those that appear rarely are discarded. This directly tells us which physical sensors can be removed from the wearable device while preserving competitive accuracy.

## Dataset

We use the MPWHAR dataset as the primary benchmark, collected using 15 CAPTIV IMU sensors placed across the full body.

**Sensor placements:** Root, Hip, Chest, Neck, Left/Right Shoulder, Left/Right Elbow, Left/Right Wrist, Left/Right Hip, Left/Right Knee, Left Ankle

**Classes:** Walking, Running, Jumping, Sitting, Standing, Lying, Cycling

**Data size:** 45 features, 7 classes, 296,548 samples, 80/20 stratified split

We also validate on six additional benchmark datasets: MPJAHAD, PAMAP2, MHEALTH, HARTH, USC-HAD, and Body Position — covering 3 to 185 features, single-sensor to full-body setups, and 2 to 12 activity classes.

## Why Tsetlin Machine

We use the Tsetlin Machine instead of Random Forest, CNN, or LightGBM because the TM learns interpretable Boolean clause rules — AND statements over binary features. A clause might say: *Root:X_bit3 AND Hip:Y_bit5 AND NOT Knee:Z_bit1*. These rules are human-readable and directly traceable back to physical sensor units.

More importantly, the TM naturally tracks how often each literal appears across all its learned rules. This frequency is a built-in measure of feature importance — no SHAP, no GradCAM, no external tool needed. This is intrinsic interpretability, not posthoc.

## How the algorithm works

1. Binarize all N features using StandardBinarizer with k bits (3, 5, or 7)
2. Train a probe TM with weighted_clauses=False on all features
3. Extract per-literal frequency from all ClauseBanks across all classes
4. Compute literal confidence: I_k = frequency / (n_classes × n_clauses) × 100%
5. Apply threshold τ: keep only literals where I_k > τ
6. Map retained literals → binary features → original features → sensors
7. Retrain a fresh TM with weighted_clauses=True on the reduced feature set
8. Evaluate accuracy — accept if drop is within δ (1% or 2%), else stop

## Results

Peak accuracy on MPWHAR (7-bit) : 98.53% with all 45 features

At −1% accuracy drop (τ=30%) : 34 features, 12 sensors, 87 literals retained (86% literal reduction)

At −2% accuracy drop (τ=40%) : 28 features, 9 sensors, 59 literals retained (90% literal reduction)

Model footprint reduced from 430 KB to 249 KB at −2% drop while staying within 2% of peak accuracy.

Validated across 9 diverse HAR datasets — 7-bit configuration achieves best peak accuracy in 7 out of 9 datasets.

## Key Observation

Core body sensors — Root, Hip, Chest, Neck, Left/Right Shoulder, Left/Right Elbow, Left/Right Wrist — consistently survive across all thresholds. Peripheral sensors like Right Elbow, Left Hip, Right Knee, and Right Hip are the first to be removed as τ increases. This is physically intuitive: trunk and lower-body rotations are the dominant signals for distinguishing walking, running, cycling, and sitting. Upper-arm and wrist sensors add marginal discriminative value and can be safely removed at the cost of only 1–2% accuracy.
