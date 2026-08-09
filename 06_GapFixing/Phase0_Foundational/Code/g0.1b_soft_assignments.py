"""
G0.1b — SOFT ASSIGNMENTS (Continuous Landscape)
Compute probability of each tumor belonging to each attractor
"""

import pandas as pd
import numpy as np
import os
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import entropy

# Paths
OUTPUT_DIR = "D:/Baashi/TNBC_project/PhaseB5_PhysicsLayer/GapFixing_2026/Phase0_Foundational/G0.1_UMAP_Stability/Results"

print("=" * 80)
print("G0.1b — SOFT ASSIGNMENTS")
print("=" * 80)

# Load consensus clusters
print("\n[1] Loading consensus clusters...")
consensus_df = pd.read_csv(os.path.join(OUTPUT_DIR, "Tables/consensus_clusters_50runs.csv"))
print(f"    Loaded {len(consensus_df)} samples")

# Load all 50 embeddings and compute cluster centers
print("\n[2] Computing attractor centers from all 50 runs...")
embed_files = sorted([f for f in os.listdir(os.path.join(OUTPUT_DIR, "Embeddings_All")) if f.startswith('umap_run_')])
print(f"    Found {len(embed_files)} embedding files")

all_centers = []
for f in embed_files:
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "Embeddings_All", f), index_col=0)
    centers = []
    for k in range(6):
        cluster_points = df[df['cluster'] == k][['UMAP1', 'UMAP2', 'UMAP3']].values
        if len(cluster_points) > 0:
            centers.append(np.mean(cluster_points, axis=0))
        else:
            centers.append(np.array([0, 0, 0]))
    all_centers.append(np.array(centers))

# Average centers across all runs
avg_centers = np.mean(np.array(all_centers), axis=0)
print(f"    Computed {len(avg_centers)} attractor centers")

# Load one embedding for each tumor
print("\n[3] Computing soft assignments...")
df = pd.read_csv(os.path.join(OUTPUT_DIR, "Embeddings_All", embed_files[0]), index_col=0)
tumor_coords = df[['UMAP1', 'UMAP2', 'UMAP3']].values

# Compute distances to each attractor center
distances = cdist(tumor_coords, avg_centers, metric='euclidean')

# Convert distances to probabilities (soft assignments)
temperature = 1.0
soft_probs = softmax(-distances / temperature, axis=1)

# Create results
soft_df = pd.DataFrame(soft_probs, 
                       columns=[f'attractor_{i}_prob' for i in range(6)],
                       index=df.index)

# Add consensus cluster and confidence
soft_df['consensus_cluster'] = consensus_df['consensus_cluster']
soft_df['confidence'] = consensus_df['confidence']

# For each tumor, find the attractor with highest probability
soft_df['max_prob_attractor'] = soft_df[[f'attractor_{i}_prob' for i in range(6)]].idxmax(axis=1).str.replace('attractor_', '').str.replace('_prob', '').astype(int)
soft_df['max_prob'] = soft_df[[f'attractor_{i}_prob' for i in range(6)]].max(axis=1)

# Compute entropy of soft assignments
soft_entropy = []
for i in range(len(soft_df)):
    probs = soft_df[[f'attractor_{i}_prob' for i in range(6)]].iloc[i].values
    soft_entropy.append(entropy(probs))
soft_df['soft_entropy'] = soft_entropy

# Save
soft_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/soft_assignments.csv"))
print(f"\n[4] Saved soft assignments to Tables/soft_assignments.csv")

# Summary
print("\n[5] Summary:")
print(f"    Soft assignment probabilities (6 attractors):")
for i in range(6):
    print(f"    Attractor {i}: mean = {soft_df[f'attractor_{i}_prob'].mean():.4f}, std = {soft_df[f'attractor_{i}_prob'].std():.4f}")

print(f"\n    Max probability per sample:")
print(f"    Mean: {soft_df['max_prob'].mean():.4f}")
print(f"    Min:  {soft_df['max_prob'].min():.4f}")
print(f"    Max:  {soft_df['max_prob'].max():.4f}")

print(f"\n    Soft entropy per sample:")
print(f"    Mean: {soft_df['soft_entropy'].mean():.4f}")
print(f"    Min:  {soft_df['soft_entropy'].min():.4f}")
print(f"    Max:  {soft_df['soft_entropy'].max():.4f}")

print("\n" + "=" * 80)
print("COMPLETE!")
print("=" * 80)