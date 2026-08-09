"""
G0.1c — SOFT ASSIGNMENT VISUALIZATION
Visualize the continuous landscape with soft assignments
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

# Paths
OUTPUT_DIR = "D:/Baashi/TNBC_project/PhaseB5_PhysicsLayer/GapFixing_2026/Phase0_Foundational/G0.1_UMAP_Stability/Results"

print("=" * 80)
print("G0.1c — SOFT ASSIGNMENT VISUALIZATION")
print("=" * 80)

# Load soft assignments
print("\n[1] Loading data...")
soft_df = pd.read_csv(os.path.join(OUTPUT_DIR, "Tables/soft_assignments.csv"), index_col=0)

# Load UMAP coordinates
df = pd.read_csv(os.path.join(OUTPUT_DIR, "Embeddings_All", "umap_run_01_seed_0.csv"), index_col=0)

# Merge
df['max_prob_attractor'] = soft_df['max_prob_attractor']
df['max_prob'] = soft_df['max_prob']
df['soft_entropy'] = soft_df['soft_entropy']

print(f"    Loaded {len(df)} samples")

# Create figure
print("\n[2] Generating figures...")
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plot 1: UMAP colored by max probability attractor
scatter1 = axes[0,0].scatter(df['UMAP1'], df['UMAP2'], 
                             c=df['max_prob_attractor'], cmap='tab10', s=50, alpha=0.7)
axes[0,0].set_title('UMAP colored by max probability attractor')
axes[0,0].set_xlabel('UMAP1')
axes[0,0].set_ylabel('UMAP2')
plt.colorbar(scatter1, ax=axes[0,0])

# Plot 2: UMAP colored by max probability (confidence of assignment)
scatter2 = axes[0,1].scatter(df['UMAP1'], df['UMAP2'], 
                             c=df['max_prob'], cmap='RdYlGn', s=50, alpha=0.7, vmin=0, vmax=0.5)
axes[0,1].set_title(f'UMAP colored by max probability (mean = {df["max_prob"].mean():.3f})')
axes[0,1].set_xlabel('UMAP1')
axes[0,1].set_ylabel('UMAP2')
plt.colorbar(scatter2, ax=axes[0,1])

# Plot 3: UMAP colored by soft entropy (uncertainty)
scatter3 = axes[1,0].scatter(df['UMAP1'], df['UMAP2'], 
                             c=df['soft_entropy'], cmap='viridis', s=50, alpha=0.7)
axes[1,0].set_title(f'UMAP colored by soft entropy (uncertainty)')
axes[1,0].set_xlabel('UMAP1')
axes[1,0].set_ylabel('UMAP2')
plt.colorbar(scatter3, ax=axes[1,0])

# Plot 4: Histogram of max probabilities
axes[1,1].hist(df['max_prob'], bins=20, color='steelblue', edgecolor='black', alpha=0.7)
axes[1,1].axvline(df['max_prob'].mean(), color='red', linestyle='--', label=f'Mean = {df["max_prob"].mean():.3f}')
axes[1,1].set_xlabel('Max probability')
axes[1,1].set_ylabel('Frequency')
axes[1,1].set_title('Distribution of max assignment probabilities')
axes[1,1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/soft_assignment_landscape.png"), dpi=300)
plt.close()
print("    Saved to Figures/soft_assignment_landscape.png")

print("\n" + "=" * 80)
print("COMPLETE!")
print("=" * 80)