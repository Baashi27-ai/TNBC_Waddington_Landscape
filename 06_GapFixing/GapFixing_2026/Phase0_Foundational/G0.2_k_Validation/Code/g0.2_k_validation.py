"""
G0.2 — k VALIDATION FOR ATTRACTORS
Determine optimal number of clusters (attractors) for TNBC landscape

Methods:
1. Elbow Method (inertia)
2. Silhouette Score
3. Gap Statistic
4. Bootstrap Stability (subsampling)

Author: Baashi
Date: 2026-08-08
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Fix encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = "D:/Baashi/TNBC_project"
INPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Phase0_Foundational/G0.1_UMAP_Stability/Results/Embeddings_All")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Phase0_Foundational/G0.2_k_Validation/Results")

# Parameters
K_MIN = 2
K_MAX = 15
N_BOOTSTRAP = 100  # Number of bootstrap samples
N_REFERENCE = 50   # Number of reference datasets for gap statistic

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Logs"), exist_ok=True)

# Log file
log_file = open(os.path.join(OUTPUT_DIR, "Logs/run_log.txt"), "w", encoding='utf-8')

def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    log_file.write(full_msg + "\n")
    log_file.flush()

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

log("=" * 80)
log("G0.2 — k VALIDATION")
log("=" * 80)

# Load first UMAP embedding (seed 0)
embed_file = os.path.join(INPUT_DIR, "umap_run_01_seed_0.csv")
log(f"\n[1] Loading data from: {embed_file}")

df = pd.read_csv(embed_file, index_col=0)
X = df[['UMAP1', 'UMAP2', 'UMAP3']].values
sample_ids = df.index.tolist()

log(f"    Loaded {len(sample_ids)} samples x {X.shape[1]} dimensions")

# ============================================================================
# STEP 2: ELBOW METHOD (Inertia)
# ============================================================================

log("\n[2] Computing elbow curve (inertia)...")

k_values = list(range(K_MIN, K_MAX + 1))
inertia_values = []
silhouette_values = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertia_values.append(kmeans.inertia_)
    silhouette_values.append(silhouette_score(X, kmeans.labels_))
    log(f"    k={k:2d}: inertia={kmeans.inertia_:.0f}, silhouette={silhouette_values[-1]:.4f}")

# ============================================================================
# STEP 3: GAP STATISTIC
# ============================================================================

log("\n[3] Computing Gap Statistic...")

def compute_gap_statistic(X, k_max, n_references=50):
    """Compute Gap Statistic for optimal k."""
    n_samples = X.shape[0]
    
    # Compute dispersion for original data
    log_dispersions = []
    for k in range(1, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        log_dispersion = np.log(kmeans.inertia_)
        log_dispersions.append(log_dispersion)
    
    # Compute dispersion for reference datasets
    ref_log_dispersions = []
    for ref in range(n_references):
        # Generate uniform random data within the range of X
        X_ref = np.random.uniform(
            low=X.min(axis=0),
            high=X.max(axis=0),
            size=(n_samples, X.shape[1])
        )
        ref_dispersions = []
        for k in range(1, k_max + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_ref)
            ref_dispersions.append(np.log(kmeans.inertia_))
        ref_log_dispersions.append(ref_dispersions)
    
    ref_log_dispersions = np.array(ref_log_dispersions)
    mean_ref_log_dispersions = ref_log_dispersions.mean(axis=0)
    std_ref_log_dispersions = ref_log_dispersions.std(axis=0)
    
    # Gap = mean_ref_log_dispersion - log_dispersion
    gap_values = mean_ref_log_dispersions - np.array(log_dispersions)
    
    # Standard error
    gap_std = std_ref_log_dispersions * np.sqrt(1 + 1/n_references)
    
    # Optimal k: smallest k with gap[k] >= gap[k+1] - gap_std[k+1]
    optimal_k = 1
    for k in range(1, k_max):
        if gap_values[k] >= gap_values[k+1] - gap_std[k+1]:
            optimal_k = k
            break
    
    return gap_values[1:], gap_std[1:], optimal_k

gap_values, gap_std, gap_optimal_k = compute_gap_statistic(X, K_MAX, N_REFERENCE)

log(f"    Gap optimal k: {gap_optimal_k}")

# ============================================================================
# STEP 4: BOOTSTRAP STABILITY
# ============================================================================

log("\n[4] Computing bootstrap stability...")

def bootstrap_stability(X, k, n_bootstrap=100):
    """Compute stability of clusters across bootstrap samples."""
    n_samples = X.shape[0]
    stability_scores = []
    
    for b in range(n_bootstrap):
        # Bootstrap sample
        idx = resample(range(n_samples), n_samples=n_samples, replace=True)
        X_boot = X[idx]
        
        # Cluster both original and bootstrap
        kmeans_orig = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_boot = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_orig.fit(X)
        kmeans_boot.fit(X_boot)
        
        # Get labels for overlap (samples that appear in bootstrap)
        # We need to map bootstrap labels back to original samples
        # Simplified: compare cluster centers
        # Compute similarity between centers
        centers_orig = kmeans_orig.cluster_centers_
        centers_boot = kmeans_boot.cluster_centers_
        
        # Find best matching between centers
        from scipy.optimize import linear_sum_assignment
        cost_matrix = -np.abs(centers_orig @ centers_boot.T)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Stability = mean of matched center similarities
        similarity = 0
        for i, j in zip(row_ind, col_ind):
            similarity += np.abs(centers_orig[i] @ centers_boot[j])
        stability_scores.append(similarity / k)
    
    return np.mean(stability_scores), np.std(stability_scores)

stability_means = []
stability_stds = []

for k in k_values:
    mean_stab, std_stab = bootstrap_stability(X, k, N_BOOTSTRAP)
    stability_means.append(mean_stab)
    stability_stds.append(std_stab)
    log(f"    k={k:2d}: stability={mean_stab:.4f} +/- {std_stab:.4f}")

# ============================================================================
# STEP 5: DETERMINE OPTIMAL k
# ============================================================================

log("\n[5] Determining optimal k...")

# Method 1: Elbow (find where inertia decrease slows)
inertia_diff = np.diff(inertia_values)
# Find elbow where diff drops below threshold
elbow_k = k_values[np.argmin(np.abs(inertia_diff - np.mean(inertia_diff)) // 2)]

# Method 2: Silhouette (maximize)
silhouette_optimal_k = k_values[np.argmax(silhouette_values)]

# Method 3: Gap Statistic (already computed)
gap_optimal_k = gap_optimal_k

# Method 4: Bootstrap Stability (choose k where stability plateaus)
# Find first k where stability > 0.7
stability_optimal_k = K_MAX
for i, k in enumerate(k_values):
    if stability_means[i] > 0.7:
        stability_optimal_k = k
        break

log(f"\n    Optimal k by Elbow:        {elbow_k}")
log(f"    Optimal k by Silhouette:   {silhouette_optimal_k}")
log(f"    Optimal k by Gap Statistic: {gap_optimal_k}")
log(f"    Optimal k by Bootstrap:    {stability_optimal_k}")

# Consensus: majority vote
k_votes = [elbow_k, silhouette_optimal_k, gap_optimal_k, stability_optimal_k]
from collections import Counter
vote_counts = Counter(k_votes)
consensus_k = vote_counts.most_common(1)[0][0]

log(f"\n    CONSENSUS optimal k: {consensus_k}")

# ============================================================================
# STEP 6: SAVE RESULTS
# ============================================================================

log("\n[6] Saving results...")

# Save summary
summary_df = pd.DataFrame({
    'k': k_values,
    'inertia': inertia_values,
    'silhouette': silhouette_values,
    'gap_statistic': gap_values[:len(k_values)],
    'gap_std': gap_std[:len(k_values)],
    'bootstrap_stability': stability_means,
    'bootstrap_std': stability_stds
})
summary_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/k_validation_summary.csv"), index=False)
log(f"    Saved summary to Tables/k_validation_summary.csv")

# Save optimal k summary
optimal_df = pd.DataFrame({
    'method': ['Elbow', 'Silhouette', 'Gap_Statistic', 'Bootstrap_Stability', 'Consensus'],
    'optimal_k': [elbow_k, silhouette_optimal_k, gap_optimal_k, stability_optimal_k, consensus_k]
})
optimal_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/optimal_k_summary.csv"), index=False)
log(f"    Saved optimal k summary to Tables/optimal_k_summary.csv")

# ============================================================================
# STEP 7: GENERATE FIGURES
# ============================================================================

log("\n[7] Generating figures...")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plot 1: Elbow Curve
ax = axes[0,0]
ax.plot(k_values, inertia_values, 'o-', color='steelblue', linewidth=2, markersize=8)
ax.axvline(elbow_k, color='red', linestyle='--', label=f'Elbow k={elbow_k}')
ax.set_xlabel('Number of Clusters (k)')
ax.set_ylabel('Inertia')
ax.set_title('Elbow Method')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Silhouette Score
ax = axes[0,1]
ax.plot(k_values, silhouette_values, 'o-', color='forestgreen', linewidth=2, markersize=8)
ax.axvline(silhouette_optimal_k, color='red', linestyle='--', label=f'Optimal k={silhouette_optimal_k}')
ax.set_xlabel('Number of Clusters (k)')
ax.set_ylabel('Silhouette Score')
ax.set_title('Silhouette Score')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Gap Statistic
ax = axes[1,0]
gap_values_plot = gap_values[:len(k_values)]
gap_std_plot = gap_std[:len(k_values)]
ax.errorbar(k_values, gap_values_plot, yerr=gap_std_plot, fmt='o-', color='darkorange', linewidth=2, markersize=8)
ax.axvline(gap_optimal_k, color='red', linestyle='--', label=f'Optimal k={gap_optimal_k}')
ax.set_xlabel('Number of Clusters (k)')
ax.set_ylabel('Gap Statistic')
ax.set_title('Gap Statistic')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 4: Bootstrap Stability
ax = axes[1,1]
ax.errorbar(k_values, stability_means, yerr=stability_stds, fmt='o-', color='purple', linewidth=2, markersize=8)
ax.axvline(stability_optimal_k, color='red', linestyle='--', label=f'Optimal k={stability_optimal_k}')
ax.axhline(0.7, color='gray', linestyle=':', label='Stability threshold (0.7)')
ax.set_xlabel('Number of Clusters (k)')
ax.set_ylabel('Bootstrap Stability')
ax.set_title('Bootstrap Stability')
ax.legend()
ax.grid(True, alpha=0.3)

plt.suptitle(f'G0.2 — k Validation Results | Consensus k = {consensus_k}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/k_validation_combined.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved combined figure to Figures/k_validation_combined.png")

# ============================================================================
# STEP 8: REPORT
# ============================================================================

log("\n[8] Generating report...")

with open(os.path.join(OUTPUT_DIR, "k_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("G0.2 — k VALIDATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Samples: {len(sample_ids)}\n")
    f.write(f"Dimensions: {X.shape[1]}\n")
    f.write(f"k range: {K_MIN} to {K_MAX}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("OPTIMAL k BY EACH METHOD\n")
    f.write("-" * 80 + "\n")
    f.write(f"Elbow Method:          k = {elbow_k}\n")
    f.write(f"Silhouette Score:      k = {silhouette_optimal_k}\n")
    f.write(f"Gap Statistic:         k = {gap_optimal_k}\n")
    f.write(f"Bootstrap Stability:   k = {stability_optimal_k}\n")
    f.write(f"CONSENSUS:             k = {consensus_k}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("DETAILED RESULTS\n")
    f.write("-" * 80 + "\n\n")
    f.write("k\tInertia\t\tSilhouette\tGap\t\tStability\n")
    f.write("---\t-------\t\t----------\t---\t\t---------\n")
    for i, k in enumerate(k_values):
        gap_val = gap_values[i] if i < len(gap_values) else np.nan
        f.write(f"{k:2d}\t{inertia_values[i]:.0f}\t\t{silhouette_values[i]:.4f}\t\t{gap_val:.4f}\t\t{stability_means[i]:.4f}\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("RECOMMENDATION\n")
    f.write("-" * 80 + "\n")
    f.write(f"Based on consensus across 4 methods, the optimal number of attractors is k = {consensus_k}.\n\n")
    
    if consensus_k == 6:
        f.write("CONFIRMATION: The original choice of k=6 is VALIDATED.\n")
    else:
        f.write(f"WARNING: Original choice of k=6 is NOT supported. Consider using k={consensus_k}.\n")

log(f"    Saved report to k_validation_report.txt")

# ============================================================================
# STEP 9: FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("G0.2 — k VALIDATION COMPLETE")
log("=" * 80)
log(f"\nCONSENSUS OPTIMAL k: {consensus_k}")
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Tables/k_validation_summary.csv")
log(f"  - Tables/optimal_k_summary.csv")
log(f"  - Figures/k_validation_combined.png")
log(f"  - k_validation_report.txt")
log("\n" + "=" * 80)

log_file.close()
print(f"\n[OK] G0.2 COMPLETE! Optimal k = {consensus_k}")

# ============================================================================
# END OF SCRIPT
# ============================================================================