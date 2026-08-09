"""
================================================================================
G0.1 — UMAP STABILITY VALIDATION (FIXED V2)
TNBC Physics Layer — Gap Fixing
================================================================================
Purpose:
    - Run UMAP 50 times with different random seeds
    - Measure consistency of attractor assignments using Adjusted Rand Index (ARI)
    - Determine if landscape is stable or artifact

Author: Baashi
Date: 2026-08-08
================================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# FIX: Set UTF-8 encoding for console output
# ============================================================================
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths
PROJECT_ROOT = "D:/Baashi/TNBC_project"
INPUT_FILE = os.path.join(PROJECT_ROOT, "results/HANDOFF_FINAL/integration/integrated_features_raw.tsv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Phase0_Foundational/G0.1_UMAP_Stability/Results")

# UMAP parameters (matching your existing X0)
UMAP_N_NEIGHBORS = 15
UMAP_N_COMPONENTS = 3
UMAP_METRIC = "cosine"
UMAP_MIN_DIST = 0.1
UMAP_SPREAD = 1.0

# Stability test parameters
N_SEEDS = 50  # Number of UMAP runs
K_CLUSTERS = 6  # Number of attractors (from your work)
ARI_THRESHOLD = 0.85  # Minimum ARI for "stable"

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Embeddings"), exist_ok=True)

# Log file - use UTF-8 encoding
log_file = open(os.path.join(OUTPUT_DIR, "run_log.txt"), "w", encoding='utf-8')

def log(msg):
    """Print and log message."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    log_file.write(full_msg + "\n")
    log_file.flush()

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

log("=" * 80)
log("G0.1 -- UMAP STABILITY VALIDATION")
log("=" * 80)
log(f"Input file: {INPUT_FILE}")
log(f"Output dir: {OUTPUT_DIR}")
log(f"Number of UMAP runs: {N_SEEDS}")
log(f"Number of clusters (k): {K_CLUSTERS}")
log(f"ARI threshold for stability: {ARI_THRESHOLD}")

# Load integrated matrix
log("\n[1] Loading integrated matrix...")

# Try reading as TSV first
df = None
try:
    df = pd.read_csv(INPUT_FILE, sep='\t', index_col=0)
    log(f"    Loaded {df.shape[0]} samples x {df.shape[1]} features (TSV format)")
except Exception as e:
    log(f"    TSV read failed: {str(e)[:50]}... trying CSV")

# Try reading as CSV if TSV failed
if df is None or df.shape[1] == 0:
    try:
        df = pd.read_csv(INPUT_FILE, index_col=0)
        log(f"    Loaded {df.shape[0]} samples x {df.shape[1]} features (CSV format)")
    except Exception as e:
        log(f"    CSV read failed: {str(e)}")
        sys.exit(1)

# Check if data loaded properly
if df is None or df.shape[0] == 0 or df.shape[1] == 0:
    log("ERROR: No data loaded. Exiting.")
    sys.exit(1)

# Get sample IDs
sample_ids = df.index.tolist()
X = df.values.astype(np.float32)

# Handle any NaN/Inf
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

log(f"    Samples: {len(sample_ids)}")
log(f"    Features: {X.shape[1]}")
log(f"    Data shape: {X.shape}")

# ============================================================================
# STEP 2: RUN UMAP WITH DIFFERENT SEEDS
# ============================================================================

log("\n[2] Running UMAP with different random seeds...")

embeddings = []
cluster_labels = []
seeds_used = []

for i, seed in enumerate(range(N_SEEDS)):
    msg = f"    Seed {seed:3d} ({i+1}/{N_SEEDS})..."
    print(msg, end="")
    
    try:
        # Run UMAP
        reducer = umap.UMAP(
            n_neighbors=UMAP_N_NEIGHBORS,
            n_components=UMAP_N_COMPONENTS,
            metric=UMAP_METRIC,
            min_dist=UMAP_MIN_DIST,
            spread=UMAP_SPREAD,
            random_state=seed,
            verbose=False,
            n_jobs=1
        )
        
        embedding = reducer.fit_transform(X)
        
        # KMeans clustering
        kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(embedding)
        
        embeddings.append(embedding)
        cluster_labels.append(labels)
        seeds_used.append(seed)
        
        print(" OK")
        log(f"    Seed {seed:3d} ({i+1}/{N_SEEDS})... OK")
        
    except Exception as e:
        print(f" ERROR: {str(e)[:60]}")
        log(f"    Seed {seed:3d} ({i+1}/{N_SEEDS})... ERROR: {str(e)[:60]}")
        continue

n_successful = len(embeddings)
log(f"\n    Completed {n_successful}/{N_SEEDS} successful runs")

if n_successful < 10:
    log("WARNING: Too few successful runs. Check UMAP installation.")
    log("Attempting to continue with available runs...")

if n_successful < 2:
    log("ERROR: Need at least 2 successful runs for ARI computation.")
    sys.exit(1)

# ============================================================================
# STEP 3: COMPUTE ADJUSTED RAND INDEX (ARI) MATRIX
# ============================================================================

log("\n[3] Computing Adjusted Rand Index (ARI) matrix...")

n_runs = len(cluster_labels)
ari_matrix = np.zeros((n_runs, n_runs))

for i in range(n_runs):
    for j in range(n_runs):
        ari_matrix[i, j] = adjusted_rand_score(cluster_labels[i], cluster_labels[j])

# ============================================================================
# STEP 4: SUMMARY STATISTICS
# ============================================================================

log("\n[4] Computing summary statistics...")

# Get upper triangle (excluding diagonal)
upper_tri_indices = np.triu_indices_from(ari_matrix, k=1)
ari_values = ari_matrix[upper_tri_indices]

if len(ari_values) == 0:
    log("ERROR: No ARI values computed. Need at least 2 runs.")
    sys.exit(1)

mean_ari = np.mean(ari_values)
std_ari = np.std(ari_values)
min_ari = np.min(ari_values)
max_ari = np.max(ari_values)
median_ari = np.median(ari_values)

log(f"\n    ARI Summary (across {len(ari_values)} pairs):")
log(f"    Mean ARI:     {mean_ari:.4f}")
log(f"    Std ARI:      {std_ari:.4f}")
log(f"    Median ARI:   {median_ari:.4f}")
log(f"    Min ARI:      {min_ari:.4f}")
log(f"    Max ARI:      {max_ari:.4f}")

# Stability verdict
if mean_ari >= 0.90:
    verdict = "[PASS] HIGHLY STABLE"
elif mean_ari >= 0.85:
    verdict = "[PASS] STABLE"
elif mean_ari >= 0.75:
    verdict = "[WARN] MODERATELY STABLE -- Proceed with caution"
elif mean_ari >= 0.60:
    verdict = "[WARN] UNSTABLE -- Investigate further"
else:
    verdict = "[FAIL] HIGHLY UNSTABLE -- Landscape is artifact!"

log(f"\n    Stability Verdict: {verdict}")

# ============================================================================
# STEP 5: SAVE RESULTS
# ============================================================================

log("\n[5] Saving results...")

# Save ARI matrix
ari_df = pd.DataFrame(ari_matrix, index=seeds_used, columns=seeds_used)
ari_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/ari_matrix.csv"))
log(f"    ARI matrix saved: Tables/ari_matrix.csv")

# Save summary
summary_df = pd.DataFrame({
    "Metric": ["mean_ari", "std_ari", "median_ari", "min_ari", "max_ari", "n_runs", "n_seeds_total"],
    "Value": [mean_ari, std_ari, median_ari, min_ari, max_ari, n_runs, N_SEEDS]
})
summary_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/ari_summary.csv"), index=False)
log(f"    Summary saved: Tables/ari_summary.csv")

# Save stability report
with open(os.path.join(OUTPUT_DIR, "stability_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("G0.1 -- UMAP STABILITY REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Input: {INPUT_FILE}\n")
    f.write(f"Samples: {len(sample_ids)}\n")
    f.write(f"Features: {X.shape[1]}\n")
    f.write(f"UMAP parameters: n_neighbors={UMAP_N_NEIGHBORS}, n_components={UMAP_N_COMPONENTS}, metric={UMAP_METRIC}\n")
    f.write(f"Number of UMAP runs: {N_SEEDS}\n")
    f.write(f"Successful runs: {n_runs}\n")
    f.write(f"Number of clusters (k): {K_CLUSTERS}\n\n")
    f.write("-" * 80 + "\n")
    f.write("ARI SUMMARY\n")
    f.write("-" * 80 + "\n")
    f.write(f"Mean ARI:     {mean_ari:.4f}\n")
    f.write(f"Std ARI:      {std_ari:.4f}\n")
    f.write(f"Median ARI:   {median_ari:.4f}\n")
    f.write(f"Min ARI:      {min_ari:.4f}\n")
    f.write(f"Max ARI:      {max_ari:.4f}\n\n")
    f.write("-" * 80 + "\n")
    f.write(f"VERDICT: {verdict}\n")
    f.write("-" * 80 + "\n\n")
    f.write("INTERPRETATION:\n")
    f.write("  ARI > 0.90  -> Highly stable -- Proceed with confidence\n")
    f.write("  ARI 0.85-0.90 -> Stable -- Proceed\n")
    f.write("  ARI 0.75-0.85 -> Moderately stable -- Report variability\n")
    f.write("  ARI 0.60-0.75 -> Unstable -- Investigate\n")
    f.write("  ARI < 0.60  -> Highly unstable -- FATAL\n")

log(f"    Stability report saved: stability_report.txt")

# ============================================================================
# STEP 6: GENERATE FIGURES
# ============================================================================

log("\n[6] Generating figures...")

# Figure 1: ARI Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(ari_matrix, 
            xticklabels=seeds_used, 
            yticklabels=seeds_used,
            cmap='RdYlGn',
            vmin=0.5, vmax=1.0,
            cbar_kws={'label': 'Adjusted Rand Index (ARI)'},
            ax=ax)
ax.set_title(f'UMAP Stability: ARI Matrix (n={n_runs} runs, k={K_CLUSTERS})\nMean ARI = {mean_ari:.4f} +/- {std_ari:.4f}')
ax.set_xlabel('UMAP Run (Seed)')
ax.set_ylabel('UMAP Run (Seed)')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/ari_heatmap.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    ARI heatmap saved: Figures/ari_heatmap.png")

# Figure 2: ARI Histogram
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(ari_values, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
ax.axvline(mean_ari, color='red', linestyle='--', linewidth=2, label=f'Mean ARI = {mean_ari:.4f}')
ax.axvline(ARI_THRESHOLD, color='green', linestyle='--', linewidth=2, label=f'Stability Threshold = {ARI_THRESHOLD}')
ax.set_xlabel('Adjusted Rand Index (ARI)')
ax.set_ylabel('Frequency')
ax.set_title(f'ARI Distribution Across {len(ari_values)} Pairwise Comparisons\nMean = {mean_ari:.4f} +/- {std_ari:.4f}')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/ari_histogram.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    ARI histogram saved: Figures/ari_histogram.png")

# Figure 3: Embedding comparison (first vs last run)
if n_runs >= 2:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # First successful run
    ax = axes[0]
    scatter1 = ax.scatter(embeddings[0][:, 0], embeddings[0][:, 1], 
                          c=cluster_labels[0], cmap='tab10', s=50, alpha=0.7)
    ax.set_title(f'UMAP Run 1 (Seed = {seeds_used[0]})')
    ax.set_xlabel('UMAP1')
    ax.set_ylabel('UMAP2')
    
    # Last successful run
    ax = axes[1]
    scatter2 = ax.scatter(embeddings[-1][:, 0], embeddings[-1][:, 1], 
                          c=cluster_labels[-1], cmap='tab10', s=50, alpha=0.7)
    ax.set_title(f'UMAP Run {n_runs} (Seed = {seeds_used[-1]})')
    ax.set_xlabel('UMAP1')
    ax.set_ylabel('UMAP2')
    
    plt.suptitle(f'UMAP Embedding Comparison\nARI between runs = {ari_matrix[0, -1]:.4f}')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figures/umap_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close()
    log(f"    UMAP comparison saved: Figures/umap_comparison.png")

# ============================================================================
# STEP 7: SAVE EMBEDDINGS (optional)
# ============================================================================

log("\n[7] Saving embeddings (selected runs)...")

for i in range(min(5, n_runs)):
    embed_df = pd.DataFrame(embeddings[i], 
                           columns=['UMAP1', 'UMAP2', 'UMAP3'],
                           index=sample_ids[:len(embeddings[i])])
    embed_df['cluster'] = cluster_labels[i]
    embed_df.to_csv(os.path.join(OUTPUT_DIR, f"Embeddings/umap_run_{i+1}_seed_{seeds_used[i]}.csv"))
log(f"    Saved {min(5, n_runs)} embedding files")

# ============================================================================
# STEP 8: FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("G0.1 -- UMAP STABILITY COMPLETE")
log("=" * 80)
log(f"\nFINAL VERDICT: {verdict}")
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Tables/ari_matrix.csv")
log(f"  - Tables/ari_summary.csv")
log(f"  - stability_report.txt")
log(f"  - Figures/ari_heatmap.png")
log(f"  - Figures/ari_histogram.png")
log(f"  - Figures/umap_comparison.png")
log(f"  - Embeddings/umap_run_*.csv")
log("\n" + "=" * 80)

log_file.close()
print("\n[OK] G0.1 COMPLETE! Check the results folder.")