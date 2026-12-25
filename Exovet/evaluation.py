"""Test-set metrics, baselines and diagnostic plots (no TensorFlow needed)."""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import auc, classification_report, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from . import plots
from .config import CLASS_NAMES, FIGURE_DIR, METRICS_JSON


def compute_metrics(y_true, probs):
    precision, recall, _ = precision_recall_curve(y_true, probs)
    pr_auc = auc(recall, precision)
    roc_auc = roc_auc_score(y_true, probs)
    return roc_auc, pr_auc


def period_breakdown(meta_test, y_test, probs):
    """Short vs long period split at the median period (metadata column 0 is koi_period)."""
    if meta_test.shape[1] == 0:
        return
    val_periods = meta_test[:, 0]
    median_period = np.median(val_periods)
    short_period_mask = val_periods <= median_period
    long_period_mask = val_periods > median_period

    print("\n--- PERFORMANCE ON SHORT PERIOD TRANSITS ---")
    short_period_preds = (probs[short_period_mask] > 0.5).astype(int)
    print(classification_report(y_test[short_period_mask], short_period_preds, target_names=CLASS_NAMES))

    print("\n--- PERFORMANCE ON LONG PERIOD TRANSITS ---")
    long_period_preds = (probs[long_period_mask] > 0.5).astype(int)
    print(classification_report(y_test[long_period_mask], long_period_preds, target_names=CLASS_NAMES))


def gradient_boosting_baseline(meta_scaled, y, train_idx, test_idx, nn_probs):
    """Gradient boosting on the 14 metadata features alone, alone vs averaged with the network."""
    gb = HistGradientBoostingClassifier(random_state=0).fit(meta_scaled[train_idx], y[train_idx])
    p_gb = gb.predict_proba(meta_scaled[test_idx])[:, 1]
    y_test = y[test_idx]
    out = {
        "gb_only_auc": round(float(roc_auc_score(y_test, p_gb)), 4),
        "nn_only_auc": round(float(roc_auc_score(y_test, nn_probs)), 4),
        "average_auc": round(float(roc_auc_score(y_test, (p_gb + nn_probs) / 2)), 4),
    }
    print("GB only :", out["gb_only_auc"])
    print("NN only :", out["nn_only_auc"])
    print("average :", out["average_auc"])
    return out


def metadata_ablation(meta_raw, y, groups):
    """Grouped 5-fold ROC-AUC of gradient boosting on subsets of the metadata features."""
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    out = {}
    for name, cols in [("all 14", slice(0, 14)), ("catalog 8", slice(0, 8)), ("diagnostic 6", slice(8, 14))]:
        s = cross_val_score(HistGradientBoostingClassifier(random_state=0), meta_raw[:, cols], y,
                            cv=cv, groups=groups, scoring="roc_auc")
        print(name, round(s.mean(), 4), "+/-", round(s.std(), 4))
        out[name] = {"mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
    return out


def accuracy_gap_summary(history_df):
    last_train_accuracy = history_df['accuracy'].iloc[-1]
    last_val_accuracy = history_df['val_accuracy'].iloc[-1]
    accuracy_difference = abs(last_train_accuracy - last_val_accuracy)

    print(f"Last Training Accuracy: {last_train_accuracy:.4f}")
    print(f"Last Validation Accuracy: {last_val_accuracy:.4f}")
    print(f"Difference between Training and Validation Accuracy: {accuracy_difference:.4f}")

    if accuracy_difference > 0.1:
        print("\nInterpretation: The model might be overfitting significantly. "
              "The large difference suggests it's performing much better on training data.")
    elif accuracy_difference > 0.05:
        print("\nInterpretation: There's some indication of overfitting. "
              "The model is generalizing reasonably well, but the gap is worth watching.")
    else:
        print("\nInterpretation: The model appears to be generalizing well, "
              "with a small difference between training and validation accuracy.")
    return float(accuracy_difference)


def run_evaluation(data, kept, test_idx, train_idx, meta_scaled, probs, history_df=None,
                   figure_dir=FIGURE_DIR, metrics_path=METRICS_JSON):
    """Everything that happens after the network has produced `probs` for the test rows."""
    y = data["y"]
    y_test = y[test_idx]
    metrics = {}

    # --- Metrics & curves ---
    roc_auc, pr_auc = compute_metrics(y_test, probs)
    print("=" * 50)
    print("     EVALUATION METRICS")
    print("=" * 50)
    print(f"ROC-AUC Score                  : {roc_auc:.4f}")
    print(f"PR-AUC (Precision-Recall Area) : {pr_auc:.4f}")
    print("=" * 50)
    metrics["roc_auc"] = round(float(roc_auc), 4)
    metrics["pr_auc"] = round(float(pr_auc), 4)
    plots.plot_pr_roc(y_test, probs, pr_auc, roc_auc, figure_dir / "pr_roc_curves.png")

    # --- Short vs long period ---
    period_breakdown(meta_scaled[test_idx], y_test, probs)

    # --- Baselines ---
    metrics["baseline"] = gradient_boosting_baseline(meta_scaled, y, train_idx, test_idx, probs)
    metrics["metadata_ablation_auc"] = metadata_ablation(data["meta_raw"], y, data["kepid"])

    # --- Training curves ---
    if history_df is not None:
        plots.plot_history(history_df, figure_dir / "training_history.png")
        metrics["train_val_accuracy_gap"] = round(accuracy_gap_summary(history_df), 4)

    # --- Confusion matrix ---
    y_pred = (probs > 0.5).astype(int)
    plots.plot_confusion(y_test, y_pred, figure_dir / "confusion_matrix.png")

    # --- Centroid vs flux for one planet-like KOI and one false positive ---
    X_loc_test = data["loc"][test_idx]
    X_cent_test = data["cent"][test_idx]
    planet_idx = np.where(y_test == 1)[0][0]
    fp_idx = np.where(y_test == 0)[0][0]
    planet_sample = {
        'flux': X_loc_test[planet_idx][:, 0],
        'centroid': np.squeeze(X_cent_test[planet_idx]),
    }
    fp_sample = {
        'flux': X_loc_test[fp_idx][:, 0],
        'centroid': np.squeeze(X_cent_test[fp_idx]),
    }
    plots.plot_centroid_vs_flux_diagnostic(planet_sample, fp_sample, figure_dir / "centroid_vs_flux.png")

    # --- A correctly predicted planet vs its NASA archive parameters ---
    test_rows = kept.iloc[test_idx].reset_index(drop=True)
    tp_indices = np.where((y_pred == 1) & (y_test == 1))[0]
    if len(tp_indices) > 0:
        tp_idx = tp_indices[0]
        plots.plot_true_positive(test_rows.iloc[tp_idx], X_loc_test[tp_idx][:, 0],
                                 figure_dir / "true_positive_example.png")
    else:
        print("No True Positive found in the test subset.")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved metrics: {metrics_path}")
    return metrics
