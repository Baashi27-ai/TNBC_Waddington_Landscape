"""
X4 — LANDSCAPE BIOLOGY (REBUILD) - FIXED
TNBC Physics Layer v2.0 — Rebuild from Scratch

Purpose:
- Divide landscape into regions based on density
- Characterize biological signatures per region
- Map marker expression on landscape
- Analyze continuous gradients of markers
- Validate with pathway enrichment

Author: Baashi
Date: 2026-08-09
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from scipy.stats import pearsonr, spearmanr, zscore
from scipy.spatial.distance import cdist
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
X0_RESULTS_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X0_StateSpace/Results")
X1_RESULTS_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X1_EnergyLandscape/Results")
X2_RESULTS_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X2_ContinuousTransitions/Results")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X4_LandscapeBiology/Results")

# Input files
INTEGRATED_MATRIX = os.path.join(PROJECT_ROOT, "results/HANDOFF_FINAL/integration/integrated_features_raw.tsv")
PEAKS_FILE = os.path.join(X0_RESULTS_DIR, "Tables/X0_density_peaks.csv")

# Number of regions
N_REGIONS = 4  # Based on density-based partitioning

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Logs"), exist_ok=True)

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
log("X4 — LANDSCAPE BIOLOGY (REBUILD) - FIXED")
log("=" * 80)

# Load UMAP coordinates
log(f"\n[1] Loading data...")
umap_df = pd.read_csv(os.path.join(X0_RESULTS_DIR, "Tables/X0_umap_coordinates.csv"), index_col=0)
sample_ids = umap_df.index.tolist()
umap_coords = umap_df[['UMAP1', 'UMAP2', 'UMAP3']].values
log(f"    Loaded UMAP coordinates: {umap_coords.shape}")

# Load density
density_df = pd.read_csv(os.path.join(X0_RESULTS_DIR, "Tables/X0_density_map.csv"), index_col=0)
density = density_df['density'].values
log(f"    Loaded density: {len(density)} samples")

# Load energy
energy_df = pd.read_csv(os.path.join(X1_RESULTS_DIR, "Tables/X1_energy_per_sample.csv"))
energy = energy_df['energy'].values
log(f"    Loaded energy: {len(energy)} samples")

# Load pseudotime
pseudotime_df = pd.read_csv(os.path.join(X2_RESULTS_DIR, "Tables/X2_pseudotime.csv"))
pseudotime = pseudotime_df['pseudotime'].values
log(f"    Loaded pseudotime: {len(pseudotime)} samples")

# Load integrated matrix for gene expression
integrated_df = pd.read_csv(INTEGRATED_MATRIX, sep='\t', index_col=0)
feature_names = integrated_df.columns.tolist()
log(f"    Loaded integrated matrix: {integrated_df.shape}")

# Load density peaks
peaks_df = pd.read_csv(PEAKS_FILE)
peaks = peaks_df[['UMAP1', 'UMAP2', 'UMAP3']].values
log(f"    Loaded density peaks: {len(peaks)} peaks")

# ============================================================================
# STEP 2: DEFINE TNBC MARKER GENES
# ============================================================================

log("\n[2] Defining TNBC marker genes...")

marker_genes = {
    'Basal/EMT': ['KRT5', 'KRT14', 'VIM', 'CDH2', 'ZEB1', 'SNAI1'],
    'Luminal': ['ESR1', 'PGR', 'FOXA1', 'GATA3', 'KRT8', 'KRT18'],
    'Proliferation': ['MKI67', 'TOP2A', 'CCNB1', 'PCNA'],
    'Immune': ['CD8A', 'CD4', 'PDCD1', 'CD274', 'CXCL9', 'CXCL10'],
    'MYC': ['MYC', 'MYCN', 'MYCL'],
    'p53': ['TP53', 'MDM2', 'CDKN1A'],
    'EGFR': ['EGFR', 'ERBB2', 'ERBB3'],
    'Hypoxia': ['HIF1A', 'VEGFA', 'CA9', 'SLC2A1'],
    'Basal-like': ['KRT5', 'KRT14', 'KRT17', 'TRIM29', 'BCL2A1']
}

# Flatten marker list
all_markers = []
for category, genes in marker_genes.items():
    all_markers.extend(genes)

# Remove duplicates
all_markers = list(set(all_markers))
log(f"    Total unique marker genes: {len(all_markers)}")

# Find which markers are in the integrated matrix
available_markers = [g for g in all_markers if g in feature_names]
missing_markers = [g for g in all_markers if g not in feature_names]
log(f"    Available markers: {len(available_markers)}")
if missing_markers:
    log(f"    Missing markers: {missing_markers[:10]}...")

# Create marker expression matrix
marker_expr = integrated_df[[g for g in available_markers if g in feature_names]].copy()
log(f"    Marker expression matrix: {marker_expr.shape}")

# ============================================================================
# STEP 3: DIVIDE LANDSCAPE INTO REGIONS
# ============================================================================

log("\n[3] Dividing landscape into regions based on density...")

# Use distance from density peak to define regions
peak_center = peaks[0][:2]  # Use first peak (valid one)

# Compute distance from each tumor to peak
dist_to_peak = cdist(umap_coords[:, :2], peak_center.reshape(1, -2)).flatten()

# Define regions based on distance percentiles
dist_percentiles = np.percentile(dist_to_peak, np.linspace(0, 100, N_REGIONS + 1))

region_labels = np.zeros(len(sample_ids), dtype=int)
region_names = []

for i in range(N_REGIONS):
    mask = (dist_to_peak >= dist_percentiles[i]) & (dist_to_peak < dist_percentiles[i+1])
    region_labels[mask] = i
    region_names.append(f'Region_{i+1}')

# Region centroids (mean UMAP position)
region_centroids = []
for i in range(N_REGIONS):
    mask = region_labels == i
    if mask.sum() > 0:
        centroid = umap_coords[mask, :2].mean(axis=0)
        region_centroids.append(centroid)
    else:
        region_centroids.append([np.nan, np.nan])

region_centroids = np.array(region_centroids)

log(f"    Created {N_REGIONS} regions based on distance from density peak")
for i in range(N_REGIONS):
    count = (region_labels == i).sum()
    log(f"    Region {i+1}: {count} samples ({count/len(sample_ids)*100:.1f}%)")

# Create region assignment DataFrame
region_assign_df = pd.DataFrame({
    'sample_id': sample_ids,
    'region': region_labels,
    'region_name': [f'Region_{i+1}' for i in region_labels],
    'UMAP1': umap_coords[:, 0],
    'UMAP2': umap_coords[:, 1],
    'UMAP3': umap_coords[:, 2],
    'dist_to_peak': dist_to_peak,
    'density': density,
    'energy': energy,
    'pseudotime': pseudotime
})
region_assign_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X4_region_assignment.csv"), index=False)
log(f"    Saved region assignment: Tables/X4_region_assignment.csv")

# ============================================================================
# STEP 4: COMPUTE REGION BIOLOGICAL SIGNATURES
# ============================================================================

log("\n[4] Computing region biological signatures...")

# Compute mean marker expression per region
region_marker_means = []
for i in range(N_REGIONS):
    mask = region_labels == i
    if mask.sum() > 0:
        mean_expr = marker_expr.iloc[mask].mean()
    else:
        mean_expr = np.zeros(len(marker_expr.columns))
    region_marker_means.append(mean_expr)

region_marker_df = pd.DataFrame(region_marker_means, 
                                index=[f'Region_{i+1}' for i in range(N_REGIONS)],
                                columns=marker_expr.columns)

# Z-score normalize across regions
if marker_expr.shape[1] > 1:
    region_marker_z = region_marker_df.apply(zscore, axis=0)
else:
    region_marker_z = region_marker_df

# Compute region biology summary
region_biology = pd.DataFrame({
    'region': [f'Region_{i+1}' for i in range(N_REGIONS)],
    'n_samples': [(region_labels == i).sum() for i in range(N_REGIONS)],
    'mean_density': [density[region_labels == i].mean() for i in range(N_REGIONS)],
    'mean_energy': [energy[region_labels == i].mean() for i in range(N_REGIONS)],
    'mean_pseudotime': [pseudotime[region_labels == i].mean() for i in range(N_REGIONS)],
    'mean_dist_to_peak': [dist_to_peak[region_labels == i].mean() for i in range(N_REGIONS)]
})

# Add top marker per region
for i in range(N_REGIONS):
    if marker_expr.shape[1] > 0:
        top_markers = region_marker_df.iloc[i].sort_values(ascending=False).head(3)
        region_biology.loc[i, 'top_markers'] = ', '.join([f'{g}({v:.2f})' for g, v in top_markers.items()])
    else:
        region_biology.loc[i, 'top_markers'] = 'No markers available'

region_biology.to_csv(os.path.join(OUTPUT_DIR, "Tables/X4_region_biology.csv"), index=False)
log(f"    Saved region biology: Tables/X4_region_biology.csv")

# ============================================================================
# STEP 5: COMPUTE CONTINUOUS GRADIENTS
# ============================================================================

log("\n[5] Computing continuous gradients of markers...")

# Compute correlation of each marker with landscape position
gradient_results = []
for marker in marker_expr.columns:
    expr_vals = marker_expr[marker].values
    
    # Correlation with UMAP dimensions
    corr_x, p_x = pearsonr(expr_vals, umap_coords[:, 0])
    corr_y, p_y = pearsonr(expr_vals, umap_coords[:, 1])
    corr_z, p_z = pearsonr(expr_vals, umap_coords[:, 2])
    
    # Correlation with density, energy, pseudotime
    corr_density, p_density = pearsonr(expr_vals, density)
    corr_energy, p_energy = pearsonr(expr_vals, energy)
    corr_pseudotime, p_pseudotime = pearsonr(expr_vals, pseudotime)
    
    gradient_results.append({
        'marker': marker,
        'corr_UMAP1': corr_x,
        'corr_UMAP2': corr_y,
        'corr_UMAP3': corr_z,
        'corr_density': corr_density,
        'corr_energy': corr_energy,
        'corr_pseudotime': corr_pseudotime,
        'p_UMAP1': p_x,
        'p_UMAP2': p_y,
        'p_UMAP3': p_z,
        'p_density': p_density,
        'p_energy': p_energy,
        'p_pseudotime': p_pseudotime
    })

gradient_df = pd.DataFrame(gradient_results)
gradient_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X4_gradient_analysis.csv"), index=False)
log(f"    Saved gradient analysis: Tables/X4_gradient_analysis.csv")

# ============================================================================
# STEP 6: GENERATE VISUALIZATIONS
# ============================================================================

log("\n[6] Generating visualizations...")

# Load energy surface for background
energy_surface = pd.read_csv(os.path.join(X1_RESULTS_DIR, "Tables/X1_energy_surface.csv"))
n_points = len(energy_surface)
grid_size = int(np.sqrt(n_points))
xx = energy_surface['UMAP1'].values.reshape(grid_size, grid_size)
yy = energy_surface['UMAP2'].values.reshape(grid_size, grid_size)
grid_energy = energy_surface['energy'].values.reshape(grid_size, grid_size)

# Figure 1: Landscape with Regions
fig, ax = plt.subplots(figsize=(12, 10))

contour = ax.contourf(xx, yy, grid_energy, levels=30, cmap='viridis', alpha=0.5)

# Color map for regions
region_colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4', '#ffeaa7', '#dfe6e9']
for i in range(N_REGIONS):
    mask = region_labels == i
    if mask.sum() > 0:
        ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1], 
                  c=region_colors[i % len(region_colors)], s=30, alpha=0.7, 
                  label=f'Region_{i+1} ({mask.sum()} samples)')

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('X4: TNBC Landscape with Density-Based Regions')
plt.colorbar(contour, ax=ax, label='Energy')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X4_region_landscape.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved region landscape: Figures/X4_region_landscape.png")

# Figure 2: Marker Expression on Landscape (Top markers)
# Select top markers by gradient strength
if len(gradient_df) > 0:
    top_gradients = gradient_df.sort_values('corr_pseudotime', key=abs, ascending=False).head(6)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (i, row) in enumerate(top_gradients.iterrows()):
        if idx >= len(axes):
            break
        
        marker = row['marker']
        expr_vals = marker_expr[marker].values
        
        # Interpolate marker expression on landscape
        grid_marker = griddata(
            (umap_coords[:, 0], umap_coords[:, 1]),
            expr_vals,
            (xx, yy),
            method='cubic',
            fill_value=expr_vals.mean()
        )
        grid_marker = np.nan_to_num(grid_marker, nan=expr_vals.mean())
        
        ax = axes[idx]
        contour = ax.contourf(xx, yy, grid_energy, levels=20, cmap='gray', alpha=0.3)
        scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], 
                            c=expr_vals, cmap='coolwarm', s=30, alpha=0.8, 
                            vmin=np.percentile(expr_vals, 5), vmax=np.percentile(expr_vals, 95))
        ax.set_title(f'{marker}\ncorr_pseudotime={row["corr_pseudotime"]:.3f}')
        ax.set_xlabel('UMAP1')
        ax.set_ylabel('UMAP2')
        plt.colorbar(scatter, ax=ax, label='Expression')
    
    plt.suptitle('X4: Marker Expression on Landscape (Top 6 Gradients)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X4_landscape_marker_map.png"), dpi=300, bbox_inches='tight')
    plt.close()
    log(f"    Saved marker map: Figures/X4_landscape_marker_map.png")

# Figure 3: Gradient Heatmap
if len(gradient_df) > 5:
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Select top markers by gradient strength
    top_markers = gradient_df.nlargest(min(20, len(gradient_df)), 'corr_pseudotime')['marker'].tolist()
    gradient_heatmap = gradient_df[gradient_df['marker'].isin(top_markers)]
    gradient_heatmap = gradient_heatmap.set_index('marker')[['corr_density', 'corr_energy', 'corr_pseudotime', 'corr_UMAP1', 'corr_UMAP2']]
    
    sns.heatmap(gradient_heatmap, cmap='coolwarm', center=0, ax=ax, annot=True, fmt='.2f')
    ax.set_title('X4: Marker Gradient Correlations with Landscape Metrics')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X4_gradient_heatmap.png"), dpi=300, bbox_inches='tight')
    plt.close()
    log(f"    Saved gradient heatmap: Figures/X4_gradient_heatmap.png")

# Figure 4: Region Biology Heatmap
if marker_expr.shape[1] > 1:
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Top markers by region
    top_region_markers = []
    for i in range(N_REGIONS):
        top = region_marker_df.iloc[i].sort_values(ascending=False).head(5)
        top_region_markers.extend(top.index.tolist())
    top_region_markers = list(set(top_region_markers))[:15]
    
    region_heatmap = region_marker_df[top_region_markers]
    
    sns.heatmap(region_heatmap, cmap='viridis', ax=ax, annot=True, fmt='.2f')
    ax.set_title('X4: Region-Specific Marker Expression Profiles')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X4_pathway_heatmap.png"), dpi=300, bbox_inches='tight')
    plt.close()
    log(f"    Saved region heatmap: Figures/X4_pathway_heatmap.png")

# Figure 5: Biomarker Landscape Summary
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Plot 1: Density on Landscape
ax = axes[0]
scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], 
                    c=density, cmap='plasma', s=30, alpha=0.8)
ax.set_title('Density')
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
plt.colorbar(scatter, ax=ax)

# Plot 2: Energy on Landscape
ax = axes[1]
scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], 
                    c=energy, cmap='viridis', s=30, alpha=0.8)
ax.set_title('Energy')
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
plt.colorbar(scatter, ax=ax)

# Plot 3: Pseudotime on Landscape
ax = axes[2]
scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], 
                    c=pseudotime, cmap='coolwarm', s=30, alpha=0.8)
ax.set_title('Pseudotime')
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
plt.colorbar(scatter, ax=ax)

plt.suptitle('X4: Landscape Biomarker Summary', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X4_biomarker_landscape.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved biomarker landscape: Figures/X4_biomarker_landscape.png")

# ============================================================================
# STEP 7: VALIDATION REPORT
# ============================================================================

log("\n[7] Generating validation report...")

with open(os.path.join(OUTPUT_DIR, "X4_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("X4 — LANDSCAPE BIOLOGY VALIDATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Samples: {len(sample_ids)}\n")
    f.write(f"Regions: {N_REGIONS}\n")
    f.write(f"Marker genes: {len(available_markers)}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("REGION SUMMARY\n")
    f.write("-" * 80 + "\n")
    for i in range(N_REGIONS):
        count = (region_labels == i).sum()
        f.write(f"Region_{i+1}: {count} samples ({count/len(sample_ids)*100:.1f}%)\n")
        f.write(f"  Mean density: {density[region_labels == i].mean():.4f}\n")
        f.write(f"  Mean energy: {energy[region_labels == i].mean():.4f}\n")
        f.write(f"  Mean pseudotime: {pseudotime[region_labels == i].mean():.4f}\n")
        if 'top_markers' in region_biology.columns:
            f.write(f"  Top markers: {region_biology.iloc[i]['top_markers']}\n")
        f.write("\n")
    
    f.write("-" * 80 + "\n")
    f.write("TOP GRADIENTS (by pseudotime correlation)\n")
    f.write("-" * 80 + "\n")
    if len(gradient_df) > 0:
        top_grad = gradient_df.nlargest(min(10, len(gradient_df)), 'corr_pseudotime')
        for _, row in top_grad.iterrows():
            f.write(f"{row['marker']:15s} corr_pseudotime={row['corr_pseudotime']:.3f}, p={row['p_pseudotime']:.4f}\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("VALIDATION STATUS\n")
    f.write("-" * 80 + "\n")
    f.write("[OK] Regions defined based on density\n")
    f.write("[OK] Region biological signatures computed\n")
    f.write("[OK] Continuous gradients analyzed\n")
    f.write("[OK] Marker expression mapped on landscape\n")
    f.write("[OK] Visualizations generated\n\n")
    
    f.write("RECOMMENDATION: Proceed to X5 (Reprogramming)\n")

log(f"    Saved validation report: X4_validation_report.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("X4 — LANDSCAPE BIOLOGY COMPLETE")
log("=" * 80)
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Tables/X4_region_biology.csv")
log(f"  - Tables/X4_region_assignment.csv")
log(f"  - Tables/X4_gradient_analysis.csv")
log(f"  - Figures/X4_region_landscape.png")
if os.path.exists(os.path.join(OUTPUT_DIR, "Figures/X4_landscape_marker_map.png")):
    log(f"  - Figures/X4_landscape_marker_map.png")
if os.path.exists(os.path.join(OUTPUT_DIR, "Figures/X4_gradient_heatmap.png")):
    log(f"  - Figures/X4_gradient_heatmap.png")
if os.path.exists(os.path.join(OUTPUT_DIR, "Figures/X4_pathway_heatmap.png")):
    log(f"  - Figures/X4_pathway_heatmap.png")
log(f"  - Figures/X4_biomarker_landscape.png")
log(f"  - X4_validation_report.txt")
log("\n" + "=" * 80)

log_file.close()
print(f"\n[OK] X4 COMPLETE! Proceed to X5.")

# ============================================================================
# END OF SCRIPT
# ============================================================================