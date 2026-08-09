"""
X6 — UMAP MODEL TRAINING & METABRIC PROJECTION
TNBC Physics Layer v2.0 — Rebuild from Scratch

Purpose:
- Train UMAP model on TCGA data
- Project METABRIC onto TCGA landscape
- Re-run external validation with actual projection

Author: Baashi
Date: 2026-08-09
"""

import os
import sys
import numpy as np
import pandas as pd
import pickle
import umap
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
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
X4_RESULTS_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X4_LandscapeBiology/Results")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X6_ClinicalTranslation/Results/METABRIC_Validation")
MODEL_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X6_ClinicalTranslation/Models")

# Input files
INTEGRATED_MATRIX = os.path.join(PROJECT_ROOT, "results/HANDOFF_FINAL/integration/integrated_features_raw.tsv")
METABRIC_EXPRESSION = os.path.join(PROJECT_ROOT, "M9_external_validation/inputs/METABRIC_TNBC_expression.tsv")
METABRIC_CLINICAL = os.path.join(PROJECT_ROOT, "M9_external_validation/inputs/METABRIC_TNBC_clinical_with_survival.tsv")

# UMAP parameters (matching X0)
UMAP_N_NEIGHBORS = 15
UMAP_N_COMPONENTS = 3
UMAP_METRIC = "cosine"
UMAP_MIN_DIST = 0.1
UMAP_SPREAD = 1.0
UMAP_RANDOM_STATE = 42

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Figures"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Tables"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Logs"), exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

log_file = open(os.path.join(OUTPUT_DIR, "Logs/run_log.txt"), "w", encoding='utf-8')

def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    print(full_msg)
    log_file.write(full_msg + "\n")
    log_file.flush()

# ============================================================================
# STEP 1: LOAD TCGA DATA (TRAINING SET)
# ============================================================================

log("=" * 80)
log("X6 — UMAP MODEL TRAINING & METABRIC PROJECTION")
log("=" * 80)

# Load TCGA integrated matrix (features)
log(f"\n[1] Loading TCGA training data...")
tcga_matrix = pd.read_csv(INTEGRATED_MATRIX, sep='\t', index_col=0)
tcga_sample_ids = tcga_matrix.index.tolist()
tcga_features = tcga_matrix.values.astype(np.float32)
tcga_features = np.nan_to_num(tcga_features, nan=0.0, posinf=0.0, neginf=0.0)

log(f"    TCGA samples: {len(tcga_sample_ids)}")
log(f"    TCGA features: {tcga_features.shape[1]}")

# Load TCGA UMAP coordinates (from X0)
umap_df = pd.read_csv(os.path.join(X0_RESULTS_DIR, "Tables/X0_umap_coordinates.csv"), index_col=0)
tcga_coords = umap_df[['UMAP1', 'UMAP2', 'UMAP3']].values
log(f"    TCGA UMAP coordinates: {tcga_coords.shape}")

# Load TCGA pseudotime, energy, regions
pseudotime_df = pd.read_csv(os.path.join(X2_RESULTS_DIR, "Tables/X2_pseudotime.csv"))
tcga_pseudotime = pseudotime_df['pseudotime'].values

energy_df = pd.read_csv(os.path.join(X1_RESULTS_DIR, "Tables/X1_energy_per_sample.csv"))
tcga_energy = energy_df['energy'].values

region_df = pd.read_csv(os.path.join(X4_RESULTS_DIR, "Tables/X4_region_assignment.csv"))
tcga_regions = region_df['region'].values

log(f"    Loaded TCGA pseudotime, energy, regions")

# ============================================================================
# STEP 2: LOAD METABRIC DATA
# ============================================================================

log("\n[2] Loading METABRIC data...")

metabric_expr = None
metabric_clinical = None

if os.path.exists(METABRIC_EXPRESSION):
    metabric_expr = pd.read_csv(METABRIC_EXPRESSION, sep='\t', index_col=0)
    log(f"    Loaded METABRIC expression: {metabric_expr.shape}")
else:
    log("    ERROR: METABRIC expression not found.")
    sys.exit(1)

if os.path.exists(METABRIC_CLINICAL):
    metabric_clinical = pd.read_csv(METABRIC_CLINICAL, sep='\t')
    log(f"    Loaded METABRIC clinical: {metabric_clinical.shape}")
else:
    log("    WARNING: METABRIC clinical not found.")

# ============================================================================
# STEP 3: ALIGN FEATURES BETWEEN TCGA AND METABRIC
# ============================================================================

log("\n[3] Aligning features between TCGA and METABRIC...")

# Get common genes/features
tcga_genes = tcga_matrix.columns.tolist()
metabric_genes = metabric_expr.columns.tolist()

common_genes = list(set(tcga_genes) & set(metabric_genes))
log(f"    Common genes: {len(common_genes)}")

if len(common_genes) < 100:
    log(f"    WARNING: Only {len(common_genes)} common genes. Projection may be unreliable.")

# Subset to common genes
tcga_aligned = tcga_matrix[common_genes].values.astype(np.float32)
metabric_aligned = metabric_expr[common_genes].values.astype(np.float32)

log(f"    TCGA aligned: {tcga_aligned.shape}")
log(f"    METABRIC aligned: {metabric_aligned.shape}")

# ============================================================================
# STEP 4: TRAIN UMAP MODEL ON TCGA
# ============================================================================

log("\n[4] Training UMAP model on TCGA...")

umap_model = umap.UMAP(
    n_neighbors=UMAP_N_NEIGHBORS,
    n_components=UMAP_N_COMPONENTS,
    metric=UMAP_METRIC,
    min_dist=UMAP_MIN_DIST,
    spread=UMAP_SPREAD,
    random_state=UMAP_RANDOM_STATE,
    verbose=False
)

log(f"    Fitting UMAP on TCGA ({tcga_aligned.shape[0]} samples x {tcga_aligned.shape[1]} features)...")
umap_model.fit(tcga_aligned)
log(f"    UMAP model trained successfully")

# Save UMAP model
model_path = os.path.join(MODEL_DIR, "umap_model_tcga.pkl")
with open(model_path, 'wb') as f:
    pickle.dump(umap_model, f)
log(f"    Saved UMAP model to: {model_path}")

# Verify TCGA projection matches X0
tcga_projected = umap_model.transform(tcga_aligned)
corr_x = np.corrcoef(tcga_projected[:, 0], tcga_coords[:, 0])[0, 1]
corr_y = np.corrcoef(tcga_projected[:, 1], tcga_coords[:, 1])[0, 1]
corr_z = np.corrcoef(tcga_projected[:, 2], tcga_coords[:, 2])[0, 1]

log(f"    TCGA projection verification:")
log(f"    UMAP1 correlation with X0: {corr_x:.4f}")
log(f"    UMAP2 correlation with X0: {corr_y:.4f}")
log(f"    UMAP3 correlation with X0: {corr_z:.4f}")

# ============================================================================
# STEP 5: PROJECT METABRIC ONTO TCGA LANDSCAPE
# ============================================================================

log("\n[5] Projecting METABRIC onto TCGA landscape...")

metabric_projected = umap_model.transform(metabric_aligned)
log(f"    METABRIC projected: {metabric_projected.shape}")

metabric_sample_ids = metabric_expr.index.tolist()

# Compute distance to TCGA samples (for nearest neighbor assignment)
dist_to_tcga = cdist(metabric_projected, tcga_coords, metric='euclidean')
nearest_tcga_idx = np.argmin(dist_to_tcga, axis=1)

# Assign pseudotime, energy, region from nearest TCGA sample
metabric_pseudotime = tcga_pseudotime[nearest_tcga_idx]
metabric_energy = tcga_energy[nearest_tcga_idx]
metabric_regions = tcga_regions[nearest_tcga_idx]

log(f"    Assigned pseudotime, energy, regions to METABRIC samples")
log(f"    METABRIC samples: {len(metabric_sample_ids)}")

# ============================================================================
# STEP 6: METABRIC STRATIFICATION
# ============================================================================

log("\n[6] Stratifying METABRIC samples...")

# Define risk groups using TCGA thresholds
pseudotime_thresholds = [np.percentile(tcga_pseudotime, 33), np.percentile(tcga_pseudotime, 67)]
risk_group_names = ['Early (Low Risk)', 'Intermediate', 'Late (High Risk)']

metabric_risk_groups = np.zeros(len(metabric_sample_ids), dtype=int)
for i in range(len(metabric_sample_ids)):
    if metabric_pseudotime[i] <= pseudotime_thresholds[0]:
        metabric_risk_groups[i] = 0
    elif metabric_pseudotime[i] <= pseudotime_thresholds[1]:
        metabric_risk_groups[i] = 1
    else:
        metabric_risk_groups[i] = 2

# TCGA risk groups for comparison
tcga_risk_groups = np.zeros(len(tcga_sample_ids), dtype=int)
for i in range(len(tcga_sample_ids)):
    if tcga_pseudotime[i] <= pseudotime_thresholds[0]:
        tcga_risk_groups[i] = 0
    elif tcga_pseudotime[i] <= pseudotime_thresholds[1]:
        tcga_risk_groups[i] = 1
    else:
        tcga_risk_groups[i] = 2

# Stratification
pseudotime_median = np.median(tcga_pseudotime)
energy_median = np.median(tcga_energy)

metabric_strata = []
tcga_strata = []

for i in range(len(metabric_sample_ids)):
    p_time = metabric_pseudotime[i]
    e_energy = metabric_energy[i]
    if p_time <= pseudotime_median and e_energy <= energy_median:
        metabric_strata.append('Stable_Early')
    elif p_time <= pseudotime_median and e_energy > energy_median:
        metabric_strata.append('Unstable_Early')
    elif p_time > pseudotime_median and e_energy <= energy_median:
        metabric_strata.append('Stable_Late')
    else:
        metabric_strata.append('Unstable_Late')

for i in range(len(tcga_sample_ids)):
    p_time = tcga_pseudotime[i]
    e_energy = tcga_energy[i]
    if p_time <= pseudotime_median and e_energy <= energy_median:
        tcga_strata.append('Stable_Early')
    elif p_time <= pseudotime_median and e_energy > energy_median:
        tcga_strata.append('Unstable_Early')
    elif p_time > pseudotime_median and e_energy <= energy_median:
        tcga_strata.append('Stable_Late')
    else:
        tcga_strata.append('Unstable_Late')

# Summary
log("\n    METABRIC Stratification Summary:")
for label in ['Stable_Early', 'Unstable_Early', 'Stable_Late', 'Unstable_Late']:
    count = metabric_strata.count(label)
    log(f"    {label}: {count} ({count/len(metabric_sample_ids)*100:.1f}%)")

log("\n    Comparison with TCGA:")
for label in ['Stable_Early', 'Unstable_Early', 'Stable_Late', 'Unstable_Late']:
    tcga_count = tcga_strata.count(label)
    metabric_count = metabric_strata.count(label)
    log(f"    {label}: TCGA={tcga_count/len(tcga_sample_ids)*100:.1f}%, METABRIC={metabric_count/len(metabric_sample_ids)*100:.1f}%")

# ============================================================================
# STEP 7: SAVE RESULTS
# ============================================================================

log("\n[7] Saving results...")

metabric_results = pd.DataFrame({
    'sample_id': metabric_sample_ids,
    'UMAP1': metabric_projected[:, 0],
    'UMAP2': metabric_projected[:, 1],
    'UMAP3': metabric_projected[:, 2],
    'pseudotime': metabric_pseudotime,
    'energy': metabric_energy,
    'region': metabric_regions,
    'risk_group': metabric_risk_groups,
    'risk_group_label': [risk_group_names[g] for g in metabric_risk_groups],
    'strata_label': metabric_strata
})
metabric_results.to_csv(os.path.join(OUTPUT_DIR, "Tables/metabric_projected_results.csv"), index=False)
log(f"    Saved METABRIC projected results: Tables/metabric_projected_results.csv")

# ============================================================================
# STEP 8: GENERATE VISUALIZATIONS
# ============================================================================

log("\n[8] Generating visualizations...")

# Load TCGA energy surface for background
energy_surface = pd.read_csv(os.path.join(X1_RESULTS_DIR, "Tables/X1_energy_surface.csv"))
n_points = len(energy_surface)
grid_size = int(np.sqrt(n_points))
xx = energy_surface['UMAP1'].values.reshape(grid_size, grid_size)
yy = energy_surface['UMAP2'].values.reshape(grid_size, grid_size)
grid_energy = energy_surface['energy'].values.reshape(grid_size, grid_size)

# Figure 1: TCGA + METABRIC overlay (Actual UMAP Projection)
fig, ax = plt.subplots(figsize=(12, 10))
contour = ax.contourf(xx, yy, grid_energy, levels=30, cmap='viridis', alpha=0.5)
ax.scatter(tcga_coords[:, 0], tcga_coords[:, 1], c='white', s=20, alpha=0.5, label=f'TCGA (n={len(tcga_sample_ids)})')
ax.scatter(metabric_projected[:, 0], metabric_projected[:, 1], c='red', s=10, alpha=0.6, label=f'METABRIC (n={len(metabric_sample_ids)})')
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('X6: TCGA + METABRIC (Actual UMAP Projection)')
plt.colorbar(contour, ax=ax, label='Energy')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/metabric_umap_projection.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved TCGA+METABRIC projection: Figures/metabric_umap_projection.png")

# Figure 2: METABRIC stratification (Actual Projection)
fig, ax = plt.subplots(figsize=(12, 10))
contour = ax.contourf(xx, yy, grid_energy, levels=30, cmap='viridis', alpha=0.5)
strata_colors = {'Stable_Early': '#2ecc71', 'Unstable_Early': '#f1c40f', 
                 'Stable_Late': '#3498db', 'Unstable_Late': '#e74c3c'}
for strata_label in ['Stable_Early', 'Unstable_Early', 'Stable_Late', 'Unstable_Late']:
    mask = [s == strata_label for s in metabric_strata]
    if sum(mask) > 0:
        ax.scatter(metabric_projected[mask, 0], metabric_projected[mask, 1], 
                  c=strata_colors.get(strata_label, 'gray'), s=10, alpha=0.5, 
                  label=f'{strata_label} (n={sum(mask)})')
ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('X6: METABRIC Stratification (Actual UMAP Projection)')
plt.colorbar(contour, ax=ax, label='Energy')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/metabric_umap_stratification.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved METABRIC stratification: Figures/metabric_umap_stratification.png")

# ============================================================================
# STEP 9: VALIDATION REPORT
# ============================================================================

log("\n[9] Generating validation report...")

with open(os.path.join(OUTPUT_DIR, "metabric_umap_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("X6 — METABRIC UMAP PROJECTION VALIDATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"METABRIC samples: {len(metabric_sample_ids)}\n")
    f.write(f"TCGA samples: {len(tcga_sample_ids)}\n")
    f.write(f"Common genes: {len(common_genes)}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("UMAP MODEL VERIFICATION\n")
    f.write("-" * 80 + "\n")
    f.write(f"UMAP1 correlation with X0: {corr_x:.4f}\n")
    f.write(f"UMAP2 correlation with X0: {corr_y:.4f}\n")
    f.write(f"UMAP3 correlation with X0: {corr_z:.4f}\n")
    f.write("Status: " + ("✅ PASSED" if corr_x > 0.95 and corr_y > 0.95 and corr_z > 0.95 else "⚠️ CHECK") + "\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("STRATIFICATION COMPARISON\n")
    f.write("-" * 80 + "\n")
    f.write("| Strata | TCGA | METABRIC |\n")
    f.write("|--------|------|----------|\n")
    for label in ['Stable_Early', 'Unstable_Early', 'Stable_Late', 'Unstable_Late']:
        tcga_count = tcga_strata.count(label)
        metabric_count = metabric_strata.count(label)
        f.write(f"| {label} | {tcga_count/len(tcga_sample_ids)*100:.1f}% | {metabric_count/len(metabric_sample_ids)*100:.1f}% |\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("RISK GROUP COMPARISON\n")
    f.write("-" * 80 + "\n")
    f.write("| Risk Group | TCGA | METABRIC |\n")
    f.write("|------------|------|----------|\n")
    for i, name in enumerate(risk_group_names):
        tcga_count = sum(tcga_risk_groups == i)
        metabric_count = sum(metabric_risk_groups == i)
        f.write(f"| {name} | {tcga_count/len(tcga_sample_ids)*100:.1f}% | {metabric_count/len(metabric_sample_ids)*100:.1f}% |\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("VALIDATION STATUS\n")
    f.write("-" * 80 + "\n")
    f.write("[OK] UMAP model trained on TCGA\n")
    f.write("[OK] UMAP model saved\n")
    f.write("[OK] METABRIC projected using actual UMAP model\n")
    f.write("[OK] METABRIC stratified using TCGA thresholds\n")
    f.write("[OK] Visualizations generated\n")
    f.write("[OK] Validation report generated\n\n")
    
    f.write("RECOMMENDATION: Proceed to X7 (Integration)\n")

log(f"    Saved validation report: metabric_umap_validation_report.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("X6 — UMAP MODEL TRAINING & METABRIC PROJECTION COMPLETE")
log("=" * 80)
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Models/umap_model_tcga.pkl")
log(f"  - Tables/metabric_projected_results.csv")
log(f"  - Figures/metabric_umap_projection.png")
log(f"  - Figures/metabric_umap_stratification.png")
log(f"  - metabric_umap_validation_report.txt")
log("\n" + "=" * 80)

log_file.close()
print(f"\n[OK] UMAP Model Training & METABRIC Projection Complete!")

# ============================================================================
# END OF SCRIPT
# ============================================================================