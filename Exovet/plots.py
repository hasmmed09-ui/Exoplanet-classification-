"""Evaluation figures. Every function saves a PNG to `out_path` and closes the figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve


def _save(fig, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_pr_roc(y_true, probs, pr_auc, roc_auc, out_path):
    precision, recall, _ = precision_recall_curve(y_true, probs)
    fpr, tpr, _ = roc_curve(y_true, probs)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    # Precision-Recall Curve
    ax[0].plot(recall, precision, color='b', lw=2, label=f'PR Curve (AUC = {pr_auc:.3f})')
    ax[0].set_xlabel('Recall (Sensitivity)')
    ax[0].set_ylabel('Precision')
    ax[0].set_title('Precision-Recall Curve')
    ax[0].grid(True, linestyle='--', alpha=0.6)
    ax[0].legend()
    # ROC Curve
    ax[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    ax[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax[1].set_xlabel('False Positive Rate')
    ax[1].set_ylabel('True Positive Rate')
    ax[1].set_title('ROC Curve')
    ax[1].grid(True, linestyle='--', alpha=0.6)
    ax[1].legend()
    fig.tight_layout()
    _save(fig, out_path)


def plot_history(history_df, out_path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    # Training & validation accuracy
    ax[0].plot(history_df['accuracy'], label='Train Accuracy')
    ax[0].plot(history_df['val_accuracy'], label='Validation Accuracy')
    ax[0].set_title('Model Accuracy')
    ax[0].set_ylabel('Accuracy')
    ax[0].set_xlabel('Epoch')
    ax[0].legend(loc='upper left')
    ax[0].grid(True, linestyle='--', alpha=0.6)
    # Training & validation loss
    ax[1].plot(history_df['loss'], label='Train Loss')
    ax[1].plot(history_df['val_loss'], label='Validation Loss')
    ax[1].set_title('Model Loss')
    ax[1].set_ylabel('Loss')
    ax[1].set_xlabel('Epoch')
    ax[1].legend(loc='upper left')
    ax[1].grid(True, linestyle='--', alpha=0.6)
    fig.tight_layout()
    _save(fig, out_path)


def plot_confusion(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Predicted Negative', 'Predicted Positive'],
                yticklabels=['Actual Negative', 'Actual Positive'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    _save(fig, out_path)


def plot_centroid_vs_flux_diagnostic(planet_data, fp_data, out_path):
    """
    Plots phase-folded relative flux alongside normalized centroid shift
    for one planet-like KOI and one false positive from the test set.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=False)
    # Extract arrays
    planet_flux, planet_cent = planet_data['flux'], planet_data['centroid']
    fp_flux, fp_cent = fp_data['flux'], fp_data['centroid']
    # Generate separate phase bins based on the length of each sequence
    bins_flux = np.arange(len(planet_flux))
    bins_cent = np.arange(len(planet_cent))

    # --- 1. Confirmed Planet Plots ---
    # Top Left: Light Curve Flux
    axes[0, 0].plot(bins_flux, planet_flux, color='navy', lw=1.5, label='Light Curve')
    axes[0, 0].set_title("Confirmed / Candidate", fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel("Relative Flux")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc='upper right')
    # Bottom Left: Centroid Shift
    axes[1, 0].plot(bins_cent, planet_cent, color='teal', lw=1.5, label='Centroid Shift')
    axes[1, 0].axhline(0, color='gray', linestyle='--', alpha=0.7)
    axes[1, 0].set_title("Centroid Shift", fontsize=11)
    axes[1, 0].set_xlabel("Bin (centered on transit)")
    axes[1, 0].set_ylabel("Normalized Shift")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(loc='upper right')

    # --- 2. False Positive Plots ---
    # Top Right: Light Curve Flux
    axes[0, 1].plot(bins_flux, fp_flux, color='crimson', lw=1.5, label='Light Curve')
    axes[0, 1].set_title("False Positive", fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc='upper right')
    # Bottom Right: Centroid Shift
    axes[1, 1].plot(bins_cent, fp_cent, color='darkorange', lw=1.5, label='Centroid Shift')
    axes[1, 1].axhline(0, color='gray', linestyle='--', alpha=0.7)
    axes[1, 1].set_title("Centroid Shift", fontsize=11)
    axes[1, 1].set_xlabel("Bin (centered on transit)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc='upper right')

    fig.tight_layout()
    _save(fig, out_path)


def plot_true_positive(tp_row, tp_flux, out_path):
    """Preprocessed local view of a correctly-predicted planet, with its NASA archive parameters."""
    kepid = tp_row['kepid']
    kepoi_name = tp_row['kepoi_name'] if 'kepoi_name' in tp_row else "Unknown"
    disposition = tp_row['koi_disposition']
    period = tp_row['koi_period']
    depth = tp_row['koi_depth']
    bins_flux = np.arange(len(tp_flux))

    print("=== FOUND TRUE POSITIVE ===")
    print(f"Kepler ID (Kepid)  : {int(kepid)}")
    print(f"KOI Name           : {kepoi_name}")
    print(f"Archive Status     : {disposition}")
    print(f"Reported Period    : {period:.4f} days")
    print(f"Reported Depth     : {depth:.1f} ppm")
    print("============================")

    fig = plt.figure(figsize=(10, 5))
    plt.plot(bins_flux, tp_flux, color='forestgreen', marker='o', markersize=3, linestyle='-',
             alpha=0.8, label='Preprocessed Local Flux View')
    # Overlay a flat line representing the approximate median baseline
    plt.axhline(0, color='gray', linestyle='--', label='Normalized Out-of-Transit Baseline')
    plt.title(f"Model True Positive vs. NASA Archive Parameters ({kepoi_name} / KIC {int(kepid)})",
              fontsize=12, fontweight='bold')
    plt.xlabel("Bin (centered on transit)", fontsize=10)
    plt.ylabel("Normalized Flux Value", fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower left')
    _save(fig, out_path)
