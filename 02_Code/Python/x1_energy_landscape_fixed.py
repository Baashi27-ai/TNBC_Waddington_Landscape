"""
X1 — ENERGY LANDSCAPE (CONTINUOUS) - FIXED
TNBC Physics Layer v2.0 — Rebuild from Scratch

Purpose:
- Compute energy for each tumor: E = -log(density) + α × entropy
- Build 3D energy surface
- Identify saddle points
- Sensitivity analysis for α

Author: Baashi
Date: 2026-08-09
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import entropy
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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
INPUT_FILE = os.path.join(PROJECT_ROOT, "results/HANDOFF_FINAL/integration/integrated_features_raw.tsv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X1_EnergyLandscape/Results")

# Energy parameters
ALPHA_VALUES = [0.5, 1.0, 2.0]  # Sensitivity analysis
DEFAULT_ALPHA = 1.0

# Grid resolution for surface
GRID_RESOLUTION = 50

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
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
log("X1 — ENERGY LANDSCAPE (CONTINUOUS) - FIXED")
log("=" * 80)

# Load UMAP coordinates
log(f"\n[1] Loading data...")
umap_df = pd.read_csv(os.path.join(X0_RESULTS_DIR, "Tables/X0_umap_coordinates.csv"), index_col=0)
sample_ids = umap_df.index.tolist()
umap_coords = umap_df[['UMAP1', 'UMAP2', 'UMAP3']].values
log(f"    Loaded UMAP coordinates: {umap_coords.shape}")

# Load density map
density_df = pd.read_csv(os.path.join(X0_RESULTS_DIR, "Tables/X0_density_map.csv"), index_col=0)
density = density_df['density'].values
log(f"    Loaded density: {len(density)} samples")

# Load integrated matrix for pathway entropy
integrated_df = pd.read_csv(INPUT_FILE, sep='\t', index_col=0)
pathway_scores = integrated_df.values
log(f"    Loaded integrated matrix: {pathway_scores.shape}")

# ============================================================================
# STEP 2: COMPUTE ENTROPY FROM PATHWAY SCORES (FIXED)
# ============================================================================

log("\n[2] Computing entropy from pathway scores...")

def compute_entropy_safe(scores):
    """Compute entropy from pathway activity scores with safe handling."""
    # Convert to float and handle NaN
    scores = np.array(scores, dtype=np.float64)
    scores = np.nan_to_num(scores, nan=0.0)
    
    # Shift to positive (add absolute minimum + small epsilon)
    min_val = scores.min()
    if min_val <= 0:
        scores = scores - min_val + 1e-10
    else:
        scores = scores + 1e-10
    
    # Normalize to probabilities
    total = scores.sum()
    if total == 0:
        probs = np.ones(len(scores)) / len(scores)  # Uniform distribution
    else:
        probs = scores / total
    
    # Compute entropy
    return entropy(probs)

entropy_values = []
for i in range(pathway_scores.shape[0]):
    ent = compute_entropy_safe(pathway_scores[i, :])
    entropy_values.append(ent)

entropy_values = np.array(entropy_values)

# Check for NaN and fix
entropy_values = np.nan_to_num(entropy_values, nan=0.0)

# Normalize entropy to [0, 1]
entropy_min = entropy_values.min()
entropy_max = entropy_values.max()
if entropy_max > entropy_min:
    entropy_normalized = (entropy_values - entropy_min) / (entropy_max - entropy_min)
else:
    entropy_normalized = np.zeros_like(entropy_values)

log(f"    Entropy range: {entropy_values.min():.4f} - {entropy_values.max():.4f}")
log(f"    Normalized entropy range: {entropy_normalized.min():.4f} - {entropy_normalized.max():.4f}")

# ============================================================================
# STEP 3: COMPUTE ENERGY FOR DIFFERENT ALPHA VALUES
# ============================================================================

log("\n[3] Computing energy for different alpha values...")

def compute_energy(density, entropy_normalized, alpha):
    """E = -log(density) + alpha * entropy"""
    # Add small epsilon to avoid log(0)
    density_safe = density + 1e-10
    energy = -np.log(density_safe) + alpha * entropy_normalized
    return energy

energy_results = {}
for alpha in ALPHA_VALUES:
    energy = compute_energy(density, entropy_normalized, alpha)
    energy_results[alpha] = energy
    log(f"    Alpha={alpha:.1f}: energy range {energy.min():.4f} - {energy.max():.4f}, mean={energy.mean():.4f}")

# Default alpha = 1.0
default_energy = energy_results[DEFAULT_ALPHA]

# ============================================================================
# STEP 4: CREATE ENERGY PER SAMPLE DATAFRAME
# ============================================================================

log("\n[4] Creating energy per sample dataframe...")

energy_df = pd.DataFrame({
    'sample_id': sample_ids,
    'UMAP1': umap_coords[:, 0],
    'UMAP2': umap_coords[:, 1],
    'UMAP3': umap_coords[:, 2],
    'density': density,
    'entropy': entropy_values,
    'entropy_normalized': entropy_normalized,
})

for alpha in ALPHA_VALUES:
    energy_df[f'energy_alpha_{alpha:.1f}'] = energy_results[alpha]

# Default energy column
energy_df['energy'] = energy_df['energy_alpha_1.0']

# Save
energy_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X1_energy_per_sample.csv"), index=False)
log(f"    Saved energy per sample: Tables/X1_energy_per_sample.csv")

# ============================================================================
# STEP 5: BUILD ENERGY SURFACE (3D GRID)
# ============================================================================

log("\n[5] Building energy surface...")

# Define grid
x_min, x_max = umap_coords[:, 0].min() - 0.5, umap_coords[:, 0].max() + 0.5
y_min, y_max = umap_coords[:, 1].min() - 0.5, umap_coords[:, 1].max() + 0.5

grid_x = np.linspace(x_min, x_max, GRID_RESOLUTION)
grid_y = np.linspace(y_min, y_max, GRID_RESOLUTION)

# Create meshgrid
xx, yy = np.meshgrid(grid_x, grid_y)

# Interpolate energy on 2D grid (for visualization)
grid_energy = griddata(
    (umap_coords[:, 0], umap_coords[:, 1]),
    default_energy,
    (xx, yy),
    method='cubic',
    fill_value=default_energy.mean()
)

# Handle any NaN in grid
grid_energy = np.nan_to_num(grid_energy, nan=default_energy.mean())

# Create surface dataframe
surface_df = pd.DataFrame({
    'UMAP1': xx.ravel(),
    'UMAP2': yy.ravel(),
    'energy': grid_energy.ravel()
})
surface_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X1_energy_surface.csv"), index=False)
log(f"    Saved energy surface: Tables/X1_energy_surface.csv")

# ============================================================================
# STEP 6: IDENTIFY SADDLE POINTS
# ============================================================================

log("\n[6] Identifying saddle points on energy surface...")

def find_saddle_points(energy_grid, xx, yy, threshold=0.5):
    """Find saddle points using gradient analysis."""
    # Compute gradients
    grad_x = np.gradient(energy_grid, axis=1)
    grad_y = np.gradient(energy_grid, axis=0)
    
    # Find points where gradient is near zero
    grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    saddle_candidates = grad_magnitude < threshold
    
    # Get coordinates
    saddle_points = []
    for i in range(saddle_candidates.shape[0]):
        for j in range(saddle_candidates.shape[1]):
            if saddle_candidates[i, j]:
                # Check if it's a saddle (not min or max)
                if i > 0 and i < saddle_candidates.shape[0]-1 and j > 0 and j < saddle_candidates.shape[1]-1:
                    neighbors = [
                        energy_grid[i-1, j], energy_grid[i+1, j],
                        energy_grid[i, j-1], energy_grid[i, j+1]
                    ]
                    center = energy_grid[i, j]
                    # Saddle: center is between neighbors
                    if (center > np.min(neighbors) and center < np.max(neighbors)):
                        saddle_points.append({
                            'UMAP1': xx[i, j],
                            'UMAP2': yy[i, j],
                            'energy': center,
                            'gradient_magnitude': grad_magnitude[i, j]
                        })
    
    return pd.DataFrame(saddle_points)

saddle_df = find_saddle_points(grid_energy, xx, yy)
saddle_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X1_saddle_points.csv"), index=False)
log(f"    Found {len(saddle_df)} saddle points")
log(f"    Saved saddle points: Tables/X1_saddle_points.csv")

# ============================================================================
# STEP 7: ALPHA SENSITIVITY ANALYSIS
# ============================================================================

log("\n[7] Alpha sensitivity analysis...")

sensitivity_df = pd.DataFrame({
    'alpha': ALPHA_VALUES,
    'energy_mean': [energy_results[a].mean() for a in ALPHA_VALUES],
    'energy_std': [energy_results[a].std() for a in ALPHA_VALUES],
    'energy_min': [energy_results[a].min() for a in ALPHA_VALUES],
    'energy_max': [energy_results[a].max() for a in ALPHA_VALUES],
})

# Correlation between alpha values
correlations = []
for i, a1 in enumerate(ALPHA_VALUES):
    for a2 in ALPHA_VALUES[i+1:]:
        corr = np.corrcoef(energy_results[a1], energy_results[a2])[0, 1]
        if not np.isnan(corr):
            correlations.append({'alpha1': a1, 'alpha2': a2, 'correlation': corr})

sensitivity_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X1_alpha_sensitivity.csv"), index=False)
log(f"    Saved alpha sensitivity: Tables/X1_alpha_sensitivity.csv")
for corr in correlations:
    log(f"    Correlation alpha={corr['alpha1']:.1f} vs alpha={corr['alpha2']:.1f}: {corr['correlation']:.4f}")

# ============================================================================
# STEP 8: GENERATE VISUALIZATIONS
# ============================================================================

log("\n[8] Generating visualizations...")

# Figure 1: 3D Energy Landscape
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Surface plot
surf = ax.plot_surface(xx, yy, grid_energy, cmap='viridis', alpha=0.8, linewidth=0, antialiased=True)

# Scatter tumors on surface
scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], default_energy,
                     c=default_energy, cmap='plasma', s=50, alpha=0.8, edgecolor='black', linewidth=0.5)

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_zlabel('Energy')
ax.set_title(f'X1: Energy Landscape (α={DEFAULT_ALPHA:.1f})')

plt.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Energy')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X1_energy_landscape_3d.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved 3D energy landscape: Figures/X1_energy_landscape_3d.png")

# Figure 2: 2D Energy Contour with Saddle Points
fig, ax = plt.subplots(figsize=(10, 8))

contour = ax.contourf(xx, yy, grid_energy, levels=30, cmap='viridis', alpha=0.8)
ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c=default_energy, cmap='plasma', s=20, alpha=0.6, edgecolor='black', linewidth=0.3)

# Plot saddle points
if len(saddle_df) > 0:
    ax.scatter(saddle_df['UMAP1'], saddle_df['UMAP2'], 
               color='red', s=100, marker='x', linewidth=3, label='Saddle Points')

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title(f'X1: Energy Contour with Saddle Points (α={DEFAULT_ALPHA:.1f})')
plt.colorbar(contour, ax=ax, label='Energy')
if len(saddle_df) > 0:
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X1_energy_landscape_2d_contour.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved 2D contour: Figures/X1_energy_landscape_2d_contour.png")

# Figure 3: Energy vs Density
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Energy vs Density
ax = axes[0]
scatter = ax.scatter(density, default_energy, c=entropy_normalized, cmap='plasma', s=50, alpha=0.7)
ax.set_xlabel('Density')
ax.set_ylabel('Energy')
ax.set_title('Energy vs Density (colored by Entropy)')
plt.colorbar(scatter, ax=ax, label='Entropy (normalized)')

# Plot 2: Energy vs Entropy
ax = axes[1]
scatter = ax.scatter(entropy_normalized, default_energy, c=density, cmap='viridis', s=50, alpha=0.7)
ax.set_xlabel('Entropy (normalized)')
ax.set_ylabel('Energy')
ax.set_title('Energy vs Entropy (colored by Density)')
plt.colorbar(scatter, ax=ax, label='Density')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X1_energy_vs_density.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved energy vs density: Figures/X1_energy_vs_density.png")

# Figure 4: Alpha Sensitivity
fig, ax = plt.subplots(figsize=(10, 6))

for alpha in ALPHA_VALUES:
    energy_vals = energy_results[alpha]
    # Filter out any NaN/Inf
    energy_vals = energy_vals[np.isfinite(energy_vals)]
    if len(energy_vals) > 0:
        ax.hist(energy_vals, bins=30, alpha=0.5, label=f'α={alpha:.1f}')

ax.set_xlabel('Energy')
ax.set_ylabel('Frequency')
ax.set_title('Alpha Sensitivity Analysis')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X1_alpha_sensitivity.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved alpha sensitivity: Figures/X1_alpha_sensitivity.png")

# ============================================================================
# STEP 9: VALIDATION REPORT
# ============================================================================

log("\n[9] Generating validation report...")

with open(os.path.join(OUTPUT_DIR, "X1_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("X1 — ENERGY LANDSCAPE VALIDATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Samples: {len(sample_ids)}\n")
    f.write(f"Alpha values tested: {ALPHA_VALUES}\n")
    f.write(f"Default alpha: {DEFAULT_ALPHA:.1f}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("ENERGY SUMMARY (α=1.0)\n")
    f.write("-" * 80 + "\n")
    f.write(f"Mean energy: {default_energy.mean():.4f}\n")
    f.write(f"Std energy:  {default_energy.std():.4f}\n")
    f.write(f"Min energy:  {default_energy.min():.4f}\n")
    f.write(f"Max energy:  {default_energy.max():.4f}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("ENTROPY SUMMARY\n")
    f.write("-" * 80 + "\n")
    f.write(f"Mean entropy: {entropy_values.mean():.4f}\n")
    f.write(f"Std entropy:  {entropy_values.std():.4f}\n")
    f.write(f"Min entropy:  {entropy_values.min():.4f}\n")
    f.write(f"Max entropy:  {entropy_values.max():.4f}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("SADDLE POINTS\n")
    f.write("-" * 80 + "\n")
    f.write(f"Number of saddle points found: {len(saddle_df)}\n")
    if len(saddle_df) > 0:
        f.write(f"Mean saddle energy: {saddle_df['energy'].mean():.4f}\n")
        f.write(f"Min saddle energy: {saddle_df['energy'].min():.4f}\n")
        f.write(f"Max saddle energy: {saddle_df['energy'].max():.4f}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("ALPHA SENSITIVITY\n")
    f.write("-" * 80 + "\n")
    for alpha in ALPHA_VALUES:
        f.write(f"α={alpha:.1f}: mean={energy_results[alpha].mean():.4f}, std={energy_results[alpha].std():.4f}\n")
    f.write("\n")
    for corr in correlations:
        f.write(f"Correlation α={corr['alpha1']:.1f} vs α={corr['alpha2']:.1f}: {corr['correlation']:.4f}\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("VALIDATION STATUS\n")
    f.write("-" * 80 + "\n")
    f.write("[OK] Entropy computed from pathway scores\n")
    f.write("[OK] Energy computed for α=0.5, 1.0, 2.0\n")
    f.write("[OK] Energy surface built\n")
    f.write(f"[OK] {len(saddle_df)} saddle points identified\n")
    f.write("[OK] Alpha sensitivity analysis complete\n")
    f.write("[OK] Visualizations generated\n\n")
    
    f.write("RECOMMENDATION: Proceed to X2 (Continuous Transitions)\n")

log(f"    Saved validation report: X1_validation_report.txt")

# ============================================================================
# STEP 10: FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("X1 — ENERGY LANDSCAPE COMPLETE")
log("=" * 80)
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Tables/X1_energy_per_sample.csv")
log(f"  - Tables/X1_energy_surface.csv")
log(f"  - Tables/X1_saddle_points.csv")
log(f"  - Tables/X1_alpha_sensitivity.csv")
log(f"  - Figures/X1_energy_landscape_3d.png")
log(f"  - Figures/X1_energy_landscape_2d_contour.png")
log(f"  - Figures/X1_energy_vs_density.png")
log(f"  - Figures/X1_alpha_sensitivity.png")
log(f"  - X1_validation_report.txt")
log("\n" + "=" * 80)

log_file.close()
print(f"\n[OK] X1 COMPLETE! Proceed to X2.")

# ============================================================================
# END OF SCRIPT
# ============================================================================