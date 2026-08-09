"""
G0.1 — SAVE ALL 50 EMBEDDINGS AND COMPUTE CONSENSUS
Purpose: Recover all 50 UMAP embeddings and compute consensus clusters
"""

import os
import sys
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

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
N_SEEDS = 50
K_CLUSTERS = 6

# Create output directories
os.makedirs(os.path.join(OUTPUT_DIR, "Embeddings_All"), exist_ok=True)

print("=" * 80)
print("G0.1 — SAVE ALL 50 EMBEDDINGS + CONSENSUS")
print("=" * 80)

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================

print("\n[1] Loading integrated matrix...")
df = pd.read_csv(INPUT_FILE, sep='\t', index_col=0)
print(f"    Loaded {df.shape[0]} samples x {df.shape[1]} features")

sample_ids = df.index.tolist()
X = df.values.astype(np.float32)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# ============================================================================
# STEP 2: RUN UMAP WITH ALL SEEDS AND SAVE ALL EMBEDDINGS
# ============================================================================

print(f"\n[2] Running UMAP with {N_SEEDS} different seeds and saving ALL embeddings...")

embeddings = []
cluster_labels = []
seeds_used = []

for i, seed in enumerate(range(N_SEEDS)):
    print(f"    Seed {seed:3d} ({i+1}/{N_SEEDS})...", end="")
    
    try:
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
        
        kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=seed, n_init=10)
        labels = kmeans.fit_predict(embedding)
        
        embeddings.append(embedding)
        cluster_labels.append(labels)
        seeds_used.append(seed)
        
        # SAVE EVERY EMBEDDING
        embed_df = pd.DataFrame(embedding, 
                               columns=['UMAP1', 'UMAP2', 'UMAP3'],
                               index=sample_ids)
        embed_df['cluster'] = labels
        embed_df.to_csv(os.path.join(OUTPUT_DIR, f"Embeddings_All/umap_run_{i+1:02d}_seed_{seed}.csv"))
        
        print(" OK")
        
    except Exception as e:
        print(f" ERROR: {str(e)[:60]}")
        continue

n_successful = len(embeddings)
print(f"\n    Completed {n_successful}/{N_SEEDS} successful runs")

# ============================================================================
# STEP 3: CONSENSUS CLUSTERING (ALL 50 RUNS)
# ============================================================================

print("\n[3] Computing consensus clusters across all 50 runs...")

labels_matrix = np.array(cluster_labels)  # runs x samples

consensus_labels = []
confidence_scores = []

for sample_idx in range(labels_matrix.shape[1]):
    labels_for_sample = labels_matrix[:, sample_idx]
    counter = Counter(labels_for_sample)
    most_common = counter.most_common(1)[0]
    consensus_labels.append(most_common[0])
    confidence_scores.append(most_common[1] / len(labels_for_sample))

# Create results dataframe
results_df = pd.DataFrame({
    'sample_id': sample_ids,
    'consensus_cluster': consensus_labels,
    'confidence': confidence_scores
})

# Save
results_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/consensus_clusters_50runs.csv"), index=False)
print(f"    Saved consensus clusters to Tables/consensus_clusters_50runs.csv")

# ============================================================================
# STEP 4: SUMMARY
# ============================================================================

print("\n[4] Summary:")

low_conf = results_df[results_df['confidence'] < 0.7]
high_conf = results_df[results_df['confidence'] >= 0.9]
print(f"    Samples with confidence < 0.7 (UNSTABLE): {len(low_conf)}")
print(f"    Samples with confidence >= 0.9 (HIGHLY STABLE): {len(high_conf)}")

print(f"\n    Confidence distribution:")
print(f"    Mean: {results_df['confidence'].mean():.4f}")
print(f"    Std:  {results_df['confidence'].std():.4f}")
print(f"    Min:  {results_df['confidence'].min():.4f}")
print(f"    Max:  {results_df['confidence'].max():.4f}")

# ============================================================================
# STEP 5: FIND UNSTABLE SAMPLES
# ============================================================================

print(f"\n[5] Unstable samples (confidence < 0.7):")
print(low_conf[['sample_id', 'consensus_cluster', 'confidence']].head(10))

print("\n" + "=" * 80)
print("COMPLETE! All 50 embeddings saved to Embeddings_All/")
print(f"Consensus results saved to Tables/consensus_clusters_50runs.csv")
print("=" * 80)