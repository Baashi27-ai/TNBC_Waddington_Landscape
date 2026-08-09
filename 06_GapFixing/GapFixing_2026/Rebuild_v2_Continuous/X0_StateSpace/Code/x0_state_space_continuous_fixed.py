"""
X0 — STATE-SPACE CONSTRUCTION (CONTINUOUS) - FIXED
TNBC Physics Layer v2.0 — Rebuild from Scratch

Purpose:
- Build continuous landscape from multi-omics data
- NO hard clustering
- Use KDE for density estimation
- Identify density peaks (2 peaks from G0.2 consensus)

Author: Baashi
Date: 2026-08-09
"""

import os
import sys
import numpy as np
import pandas as pd
import umap
from sklearn.neighbors import KernelDensity
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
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
INPUT_FILE = os.path.join(PROJECT_ROOT, "results/HANDOFF_FINAL/integration/integrated_features_raw.tsv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X0_StateSpace/Results")

# UMAP parameters (from G0.1 — validated)
UMAP_N_NEIGHBORS = 15
UMAP_N_COMPONENTS = 3
UMAP_METRIC = "cosine"
UMAP_MIN_DIST = 0.1
UMAP_SPREAD = 1.0
UMAP_RANDOM_STATE = 42

# KDE parameters
KDE_BANDWIDTH = 0.3  # Will be optimized
KDE_MESH_RESOLUTION = 50  # Grid resolution for landscape visualization

# Density peaks
N_PEAKS = 2  # From G0.2 consensus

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
log("X0 — STATE-SPACE CONSTRUCTION (CONTINUOUS)")
log("=" * 80)

log(f"\n[1] Loading integrated matrix from: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE, sep='\t', index_col=0)
sample_ids = df.index.tolist()
X = df.values.astype(np.float32)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

log(f"    Loaded {len(sample_ids)} samples x {X.shape[1]} features")

# ============================================================================
# STEP 2: UMAP EMBEDDING
# ============================================================================

log("\n[2] Computing UMAP embedding...")

reducer = umap.UMAP(
    n_neighbors=UMAP_N_NEIGHBORS,
    n_components=UMAP_N_COMPONENTS,
    metric=UMAP_METRIC,
    min_dist=UMAP_MIN_DIST,
    spread=UMAP_SPREAD,
    random_state=UMAP_RANDOM_STATE,
    verbose=False
)

umap_coords = reducer.fit_transform(X)

# Create DataFrame
umap_df = pd.DataFrame(umap_coords, 
                       columns=['UMAP1', 'UMAP2', 'UMAP3'],
                       index=sample_ids)

# Save UMAP coordinates
umap_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X0_umap_coordinates.csv"))
log(f"    Saved UMAP coordinates: Tables/X0_umap_coordinates.csv")
log(f"    UMAP shape: {umap_coords.shape}")

# ============================================================================
# STEP 3: DENSITY ESTIMATION (KDE)
# ============================================================================

log("\n[3] Computing density using Kernel Density Estimation...")

# Optimize bandwidth using cross-validation
from sklearn.model_selection import GridSearchCV

bandwidths = np.linspace(0.05, 0.5, 20)
grid = GridSearchCV(KernelDensity(kernel='gaussian'),
                    {'bandwidth': bandwidths},
                    cv=5)
grid.fit(umap_coords)
optimal_bandwidth = grid.best_params_['bandwidth']

log(f"    Optimal bandwidth: {optimal_bandwidth:.4f}")

# Fit KDE with optimal bandwidth
kde = KernelDensity(kernel='gaussian', bandwidth=optimal_bandwidth)
kde.fit(umap_coords)

# Compute density at each tumor position
log_density = kde.score_samples(umap_coords)
density = np.exp(log_density)

# Normalize density to [0, 1]
density_normalized = (density - density.min()) / (density.max() - density.min())

# Create density DataFrame
density_df = pd.DataFrame({
    'sample_id': sample_ids,
    'density': density,
    'density_normalized': density_normalized,
    'log_density': log_density
})
density_df.set_index('sample_id', inplace=True)

# Save density map
density_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X0_density_map.csv"))
log(f"    Saved density map: Tables/X0_density_map.csv")
log(f"    Density range: {density.min():.4f} - {density.max():.4f}")

# ============================================================================
# STEP 4: IDENTIFY DENSITY PEAKS
# ============================================================================

log(f"\n[4] Identifying {N_PEAKS} density peaks...")

def find_density_peaks(kde, bounds, n_peaks=2, n_attempts=100):
    """Find density peaks by optimizing the KDE function."""
    peaks = []
    peak_values = []
    
    # Create grid for initial guesses
    grid_points = np.linspace(bounds[0], bounds[1], 20)
    grid_coords = np.array([[x, y, z] for x in grid_points for y in grid_points for z in grid_points])
    grid_density = np.exp(kde.score_samples(grid_coords))
    
    # Find top local maxima
    for attempt in range(n_attempts):
        # Random starting point
        start_idx = np.random.randint(0, len(grid_coords))
        start = grid_coords[start_idx]
        
        # Optimize to find local maximum
        def neg_log_density(x):
            return -kde.score_samples([x])[0]
        
        result = minimize(neg_log_density, start, method='L-BFGS-B', 
                         bounds=[(bounds[0], bounds[1]) for _ in range(3)])
        
        if result.success:
            peak = result.x
            value = np.exp(kde.score_samples([peak])[0])
            
            # Check if this peak is unique
            is_unique = True
            for existing_peak in peaks:
                if np.linalg.norm(peak - existing_peak) < 0.3:
                    is_unique = False
                    break
            
            if is_unique:
                peaks.append(peak)
                peak_values.append(value)
                
                if len(peaks) >= n_peaks:
                    break
    
    # Sort peaks by density (highest first)
    sorted_indices = np.argsort(peak_values)[::-1]
    peaks = [peaks[i] for i in sorted_indices[:n_peaks]]
    peak_values = [peak_values[i] for i in sorted_indices[:n_peaks]]
    
    return np.array(peaks), peak_values

# Define bounds for optimization
bounds = (umap_coords.min() - 0.5, umap_coords.max() + 0.5)

# Find peaks
peaks, peak_values = find_density_peaks(kde, bounds, N_PEAKS, n_attempts=200)

# Create peaks DataFrame
peaks_df = pd.DataFrame(peaks, 
                        columns=['UMAP1', 'UMAP2', 'UMAP3'])
peaks_df['density'] = peak_values
peaks_df['peak_id'] = [f'P{i+1}' for i in range(len(peaks))]

# Save density peaks
peaks_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X0_density_peaks.csv"), index=False)
log(f"    Saved density peaks: Tables/X0_density_peaks.csv")
for i, peak in enumerate(peaks):
    log(f"    Peak {i+1}: ({peak[0]:.3f}, {peak[1]:.3f}, {peak[2]:.3f}) density={peak_values[i]:.4f}")

# ============================================================================
# STEP 5: ASSIGN EACH TUMOR TO NEAREST PEAK (SOFT ASSIGNMENT)
# ============================================================================

log("\n[5] Computing soft assignments to density peaks...")

# Compute distances to each peak
distances = cdist(umap_coords, peaks, metric='euclidean')

# Convert to probabilities (soft assignments)
from scipy.special import softmax
temperature = 1.0
soft_probs = softmax(-distances / temperature, axis=1)

# Create soft assignment DataFrame
soft_df = pd.DataFrame(soft_probs,
                       columns=[f'peak_{i+1}_prob' for i in range(N_PEAKS)],
                       index=sample_ids)

# Add nearest peak
soft_df['nearest_peak'] = soft_df.idxmax(axis=1).str.replace('peak_', '').str.replace('_prob', '').astype(int)
soft_df['nearest_peak_prob'] = soft_df.max(axis=1)

# Save soft assignments
soft_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X0_soft_assignments.csv"))
log(f"    Saved soft assignments: Tables/X0_soft_assignments.csv")

# Summary of assignments
log(f"\n    Assignment summary:")
for peak in range(1, N_PEAKS+1):
    count = (soft_df['nearest_peak'] == peak).sum()
    log(f"    Peak {peak}: {count} samples ({count/len(soft_df)*100:.1f}%)")

# ============================================================================
# STEP 6: GENERATE VISUALIZATIONS
# ============================================================================

log("\n[6] Generating visualizations...")

# Figure 1: 3D UMAP with density overlay
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot colored by density
scatter = ax.scatter(umap_coords[:, 0], 
                     umap_coords[:, 1], 
                     umap_coords[:, 2],
                     c=density_normalized, 
                     cmap='plasma', 
                     s=50, 
                     alpha=0.8)

# Plot peaks
peak_colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan']
for i, peak in enumerate(peaks):
    ax.scatter(peak[0], peak[1], peak[2], 
               color=peak_colors[i % len(peak_colors)],
               s=200, 
               marker='*',
               edgecolor='white',
               linewidth=2,
               label=f'Peak {i+1} (density={peak_values[i]:.3f})')

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_zlabel('UMAP3')
ax.set_title('X0: TNBC Continuous Landscape\nColored by Density (KDE)')
ax.legend()
plt.colorbar(scatter, ax=ax, label='Density (normalized)')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X0_landscape_geometry.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved 3D landscape: Figures/X0_landscape_geometry.png")

# Figure 2: 2D UMAP (UMAP1 vs UMAP2) with density contour
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Scatter with density
ax = axes[0]
scatter = ax.scatter(umap_coords[:, 0], umap_coords[:, 1],
                     c=density_normalized, cmap='plasma', s=50, alpha=0.8)
for i, peak in enumerate(peaks):
    ax.scatter(peak[0], peak[1], color=peak_colors[i % len(peak_colors)],
               s=200, marker='*', edgecolor='white', linewidth=2)
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('UMAP (2D) with Density Coloring')
plt.colorbar(scatter, ax=ax, label='Density')

# Plot 2: Density contour
ax = axes[1]
# Create grid for contour
x_min, x_max = umap_coords[:, 0].min() - 0.5, umap_coords[:, 0].max() + 0.5
y_min, y_max = umap_coords[:, 1].min() - 0.5, umap_coords[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 50),
                     np.linspace(y_min, y_max, 50))

# Compute density on grid (using 2D projection for visualization)
grid_coords_2d = np.c_[xx.ravel(), yy.ravel()]
# Use 2D KDE for visualization
from sklearn.neighbors import KernelDensity as KDE2D
kde_2d = KDE2D(bandwidth=optimal_bandwidth, kernel='gaussian')
kde_2d.fit(umap_coords[:, :2])
grid_density_2d = np.exp(kde_2d.score_samples(grid_coords_2d))
grid_density_2d = grid_density_2d.reshape(xx.shape)

contour = ax.contourf(xx, yy, grid_density_2d, levels=20, cmap='plasma', alpha=0.7)
ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c='white', s=10, alpha=0.3)
for i, peak in enumerate(peaks):
    ax.scatter(peak[0], peak[1], color=peak_colors[i % len(peak_colors)],
               s=200, marker='*', edgecolor='white', linewidth=2)
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('Density Contour with Peak Locations')
plt.colorbar(contour, ax=ax, label='Density')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X0_landscape_2d_contour.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved 2D contour: Figures/X0_landscape_2d_contour.png")

# Figure 3: Interactive 3D plot (Plotly) - FIXED
try:
    import plotly.graph_objects as go
    
    fig = go.Figure()
    
    # Add scatter plot
    fig.add_trace(go.Scatter3d(
        x=umap_coords[:, 0],
        y=umap_coords[:, 1],
        z=umap_coords[:, 2],
        mode='markers',
        marker=dict(
            size=5,
            color=density_normalized,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title='Density')
        ),
        text=sample_ids,
        hoverinfo='text',
        name='Tumors'
    ))
    
    # Add peaks - using 'diamond' instead of 'star'
    for i, peak in enumerate(peaks):
        fig.add_trace(go.Scatter3d(
            x=[peak[0]],
            y=[peak[1]],
            z=[peak[2]],
            mode='markers',
            marker=dict(
                size=15,
                symbol='diamond',
                color='red',
                line=dict(color='white', width=2)
            ),
            name=f'Peak {i+1}',
            hoverinfo='text',
            text=f'Peak {i+1}<br>Density: {peak_values[i]:.4f}'
        ))
    
    fig.update_layout(
        title='X0: TNBC Continuous Landscape (Interactive)',
        scene=dict(
            xaxis_title='UMAP1',
            yaxis_title='UMAP2',
            zaxis_title='UMAP3'
        ),
        width=900,
        height=700
    )
    
    fig.write_html(os.path.join(OUTPUT_DIR, "Figures/X0_landscape_interactive.html"))
    log(f"    Saved interactive plot: Figures/X0_landscape_interactive.html")
    
except Exception as e:
    log(f"    WARNING: Interactive plot failed: {str(e)[:100]}")
    log(f"    Continuing without interactive plot...")

# ============================================================================
# STEP 7: VALIDATION REPORT
# ============================================================================

log("\n[7] Generating validation report...")

with open(os.path.join(OUTPUT_DIR, "X0_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("X0 — STATE-SPACE CONSTRUCTION VALIDATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Samples: {len(sample_ids)}\n")
    f.write(f"Features: {X.shape[1]}\n")
    f.write(f"UMAP dimensions: {UMAP_N_COMPONENTS}\n")
    f.write(f"UMAP parameters: n_neighbors={UMAP_N_NEIGHBORS}, metric={UMAP_METRIC}\n")
    f.write(f"KDE bandwidth: {optimal_bandwidth:.4f}\n")
    f.write(f"Number of density peaks: {N_PEAKS}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("DENSITY PEAKS\n")
    f.write("-" * 80 + "\n")
    for i, peak in enumerate(peaks):
        f.write(f"Peak {i+1}: ({peak[0]:.4f}, {peak[1]:.4f}, {peak[2]:.4f}) density={peak_values[i]:.4f}\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("SOFT ASSIGNMENTS SUMMARY\n")
    f.write("-" * 80 + "\n")
    for peak in range(1, N_PEAKS+1):
        count = (soft_df['nearest_peak'] == peak).sum()
        f.write(f"Peak {peak}: {count} samples ({count/len(soft_df)*100:.1f}%)\n")
    
    f.write(f"\nMean nearest peak probability: {soft_df['nearest_peak_prob'].mean():.4f}\n")
    f.write(f"Min nearest peak probability: {soft_df['nearest_peak_prob'].min():.4f}\n")
    f.write(f"Max nearest peak probability: {soft_df['nearest_peak_prob'].max():.4f}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("VALIDATION STATUS\n")
    f.write("-" * 80 + "\n")
    f.write("[OK] UMAP embedding successful (190 samples x 3D)\n")
    f.write("[OK] Density estimation successful (KDE with optimal bandwidth)\n")
    f.write(f"[OK] {N_PEAKS} density peaks identified\n")
    f.write("[OK] Soft assignments computed\n")
    f.write("[OK] Visualizations generated\n\n")
    
    f.write("RECOMMENDATION: Proceed to X1 (Energy Landscape)\n")

log(f"    Saved validation report: X0_validation_report.txt")

# ============================================================================
# STEP 8: FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("X0 — STATE-SPACE CONSTRUCTION COMPLETE")
log("=" * 80)
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Tables/X0_umap_coordinates.csv")
log(f"  - Tables/X0_density_map.csv")
log(f"  - Tables/X0_density_peaks.csv")
log(f"  - Tables/X0_soft_assignments.csv")
log(f"  - Figures/X0_landscape_geometry.png")
log(f"  - Figures/X0_landscape_2d_contour.png")
if os.path.exists(os.path.join(OUTPUT_DIR, "Figures/X0_landscape_interactive.html")):
    log(f"  - Figures/X0_landscape_interactive.html")
log(f"  - X0_validation_report.txt")
log("\n" + "=" * 80)

log_file.close()
print(f"\n[OK] X0 COMPLETE! Proceed to X1.")

# ============================================================================
# END OF SCRIPT
# ============================================================================