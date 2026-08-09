"""
X3 — DRUG FORCES (CONTINUOUS — REBUILD) - FINAL
TNBC Physics Layer v2.0 — Rebuild from Scratch

Using existing drug force vectors from PhaseB5
Actual columns: drug_name, force_mag, vec_x, vec_y, vec_z, compound_id, moa, target
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = "D:/Baashi/TNBC_project"
X0_RESULTS_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X0_StateSpace/Results")
X1_RESULTS_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X1_EnergyLandscape/Results")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X3_DrugForces/Results")

# Existing drug force data
EXISTING_FORCES = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/results/X3_drug_forces/drug_force_vectors_annotated.tsv")
EXISTING_TRANSITIONS = os.path.join(PROJECT_ROOT, "PhaseB5_PhysicsLayer/results/X3_drug_forces/drug_state_transitions_annotated.tsv")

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
# STEP 1: LOAD LANDSCAPE DATA
# ============================================================================

log("=" * 80)
log("X3 — DRUG FORCES (CONTINUOUS — REBUILD) - FINAL")
log("=" * 80)

# Load UMAP coordinates
log(f"\n[1] Loading landscape data...")
umap_df = pd.read_csv(os.path.join(X0_RESULTS_DIR, "Tables/X0_umap_coordinates.csv"), index_col=0)
sample_ids = umap_df.index.tolist()
umap_coords = umap_df[['UMAP1', 'UMAP2', 'UMAP3']].values
log(f"    Loaded UMAP coordinates: {umap_coords.shape}")

# Load energy surface
energy_surface = pd.read_csv(os.path.join(X1_RESULTS_DIR, "Tables/X1_energy_surface.csv"))
n_points = len(energy_surface)
grid_size = int(np.sqrt(n_points))
log(f"    Energy surface grid: {grid_size}x{grid_size} ({n_points} points)")

xx = energy_surface['UMAP1'].values.reshape(grid_size, grid_size)
yy = energy_surface['UMAP2'].values.reshape(grid_size, grid_size)
grid_energy = energy_surface['energy'].values.reshape(grid_size, grid_size)

# ============================================================================
# STEP 2: LOAD DRUG FORCE DATA
# ============================================================================

log("\n[2] Loading drug force data...")

force_df = None
if os.path.exists(EXISTING_FORCES):
    force_df = pd.read_csv(EXISTING_FORCES, sep='\t')
    log(f"    Loaded existing force vectors: {force_df.shape}")
    log(f"    Columns: {force_df.columns.tolist()}")
    
    # Rename columns to standard names
    force_df = force_df.rename(columns={
        'drug_name': 'drug_name',
        'force_mag': 'force_magnitude',
        'vec_x': 'force_x',
        'vec_y': 'force_y',
        'vec_z': 'force_z',
        'compound_id': 'compound_id',
        'compound_name': 'compound_name',
        'moa': 'moa',
        'target': 'target'
    })
    
    # Keep relevant columns
    keep_cols = ['drug_name', 'force_magnitude', 'force_x', 'force_y', 'force_z', 
                 'compound_id', 'compound_name', 'moa', 'target', 'hits']
    existing_cols = [c for c in keep_cols if c in force_df.columns]
    force_df = force_df[existing_cols]
    
    # Sort by force magnitude
    force_df = force_df.sort_values('force_magnitude', ascending=False)
    
    log(f"    Total drugs: {len(force_df)}")
    log(f"    Mean force magnitude: {force_df['force_magnitude'].mean():.4f}")
    log(f"    Max force magnitude: {force_df['force_magnitude'].max():.4f}")
    log(f"    Min force magnitude: {force_df['force_magnitude'].min():.4f}")
else:
    log("    ERROR: No existing force data found. Exiting.")
    sys.exit(1)

# Save force vectors
force_df.to_csv(os.path.join(OUTPUT_DIR, "Tables/X3_drug_force_vectors.csv"), index=False)
log(f"    Saved drug force vectors: Tables/X3_drug_force_vectors.csv")

# ============================================================================
# STEP 3: TOP DRUGS
# ============================================================================

log("\n[3] Top 10 drugs by force magnitude:")
for i, row in force_df.head(10).iterrows():
    drug_name = row['drug_name'][:40] if 'drug_name' in row else str(i)
    moa = row['moa'] if 'moa' in row and pd.notna(row['moa']) else 'unknown'
    target = row['target'] if 'target' in row and pd.notna(row['target']) else 'unknown'
    log(f"    {i+1:2d}. {drug_name:40s} mag={row['force_magnitude']:.4f} | {moa} | {target}")

# ============================================================================
# STEP 4: GENERATE VISUALIZATIONS
# ============================================================================

log("\n[4] Generating visualizations...")

# Figure 1: Drug Forces on Landscape
fig, ax = plt.subplots(figsize=(14, 12))

contour = ax.contourf(xx, yy, grid_energy, levels=30, cmap='viridis', alpha=0.6)

top_force_drugs = force_df.head(10)
colors = plt.cm.tab10(np.linspace(0, 1, len(top_force_drugs)))

for i, (idx, row) in enumerate(top_force_drugs.iterrows()):
    start_x = np.mean(xx)
    start_y = np.mean(yy)
    force_x = row['force_x'] * 2 if 'force_x' in row and not np.isnan(row['force_x']) else 0
    force_y = row['force_y'] * 2 if 'force_y' in row and not np.isnan(row['force_y']) else 0
    
    # Skip if force is zero
    if abs(force_x) < 0.001 and abs(force_y) < 0.001:
        continue
    
    # Get drug label
    drug_label = row['drug_name'][:25] if 'drug_name' in row else str(i)
    
    ax.arrow(start_x, start_y, force_x, force_y, 
             head_width=0.3, head_length=0.3, 
             fc=colors[i], ec=colors[i], alpha=0.8, linewidth=2,
             label=f"{drug_label} (mag={row['force_magnitude']:.2f})")

ax.set_xlabel('UMAP1')
ax.set_ylabel('UMAP2')
ax.set_title('X3: Drug Forces on Landscape (Top 10 Drugs)')
plt.colorbar(contour, ax=ax, label='Energy')
ax.legend(loc='upper right', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X3_drug_landscape_visualization.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved drug landscape visualization: Figures/X3_drug_landscape_visualization.png")

# Figure 2: Force Magnitude Distribution
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(force_df['force_magnitude'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
ax.axvline(force_df['force_magnitude'].mean(), color='red', linestyle='--', 
           label=f"Mean = {force_df['force_magnitude'].mean():.3f}")
ax.set_xlabel('Force Magnitude')
ax.set_ylabel('Frequency')
ax.set_title('X3: Drug Force Magnitude Distribution')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X3_drug_force_distribution.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved force distribution: Figures/X3_drug_force_distribution.png")

# Figure 3: Top Drugs Bar Chart
fig, ax = plt.subplots(figsize=(12, 8))
top_drugs_plot = force_df.head(20)
drug_labels = [d[:30] for d in top_drugs_plot['drug_name'].values]
ax.barh(drug_labels, top_drugs_plot['force_magnitude'].values, color='steelblue')
ax.set_xlabel('Force Magnitude')
ax.set_ylabel('Drug')
ax.set_title('X3: Top 20 Drugs by Force Magnitude')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X3_drug_force_top20.png"), dpi=300, bbox_inches='tight')
plt.close()
log(f"    Saved top drugs: Figures/X3_drug_force_top20.png")

# Figure 4: Drug Class Effects (by MOA)
if 'moa' in force_df.columns:
    # Clean MOA: replace NaN with 'unknown'
    force_df['moa_clean'] = force_df['moa'].fillna('unknown')
    # Get top MOA classes
    moa_counts = force_df['moa_clean'].value_counts()
    top_moas = moa_counts[moa_counts >= 3].index.tolist()
    
    if len(top_moas) > 1:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Filter to top MOAs
        filtered_df = force_df[force_df['moa_clean'].isin(top_moas)]
        class_means = filtered_df.groupby('moa_clean')['force_magnitude'].mean().sort_values(ascending=False)
        class_std = filtered_df.groupby('moa_clean')['force_magnitude'].std()
        
        # Bar plot with error bars
        bars = ax.bar(class_means.index, class_means.values, 
                     yerr=class_std.values, capsize=5,
                     color='steelblue', alpha=0.7)
        ax.set_xlabel('Mechanism of Action')
        ax.set_ylabel('Mean Force Magnitude')
        ax.set_title('X3: Drug Class Effects on TNBC Landscape (by MOA)')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X3_drug_class_effects.png"), dpi=300, bbox_inches='tight')
        plt.close()
        log(f"    Saved drug class effects: Figures/X3_drug_class_effects.png")

# Figure 5: Target-based effects
if 'target' in force_df.columns:
    force_df['target_clean'] = force_df['target'].fillna('unknown')
    target_counts = force_df['target_clean'].value_counts()
    top_targets = target_counts[target_counts >= 3].index.tolist()
    
    if len(top_targets) > 1:
        fig, ax = plt.subplots(figsize=(12, 8))
        
        filtered_df = force_df[force_df['target_clean'].isin(top_targets)]
        target_means = filtered_df.groupby('target_clean')['force_magnitude'].mean().sort_values(ascending=False)
        
        target_means.plot(kind='bar', ax=ax, color='coral', alpha=0.7)
        ax.set_xlabel('Target')
        ax.set_ylabel('Mean Force Magnitude')
        ax.set_title('X3: Target-Based Effects on TNBC Landscape')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "Figures/X3_drug_target_effects.png"), dpi=300, bbox_inches='tight')
        plt.close()
        log(f"    Saved target effects: Figures/X3_drug_target_effects.png")

# ============================================================================
# STEP 5: VALIDATION REPORT
# ============================================================================

log("\n[5] Generating validation report...")

with open(os.path.join(OUTPUT_DIR, "X3_validation_report.txt"), "w", encoding='utf-8') as f:
    f.write("=" * 80 + "\n")
    f.write("X3 — DRUG FORCES VALIDATION REPORT\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Drugs analyzed: {len(force_df)}\n")
    f.write(f"Samples: {len(sample_ids)}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("FORCE VECTORS SUMMARY\n")
    f.write("-" * 80 + "\n")
    f.write(f"Mean force magnitude: {force_df['force_magnitude'].mean():.4f}\n")
    f.write(f"Std force magnitude: {force_df['force_magnitude'].std():.4f}\n")
    f.write(f"Min force magnitude: {force_df['force_magnitude'].min():.4f}\n")
    f.write(f"Max force magnitude: {force_df['force_magnitude'].max():.4f}\n\n")
    
    f.write("-" * 80 + "\n")
    f.write("TOP 10 DRUGS BY FORCE MAGNITUDE\n")
    f.write("-" * 80 + "\n")
    for i, row in force_df.head(10).iterrows():
        drug_name = row['drug_name'][:40] if 'drug_name' in row else str(i)
        moa = row['moa'] if 'moa' in row and pd.notna(row['moa']) else 'unknown'
        target = row['target'] if 'target' in row and pd.notna(row['target']) else 'unknown'
        f.write(f"{i+1:2d}. {drug_name:40s} mag={row['force_magnitude']:.4f} | {moa} | {target}\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("MOA DISTRIBUTION\n")
    f.write("-" * 80 + "\n")
    if 'moa' in force_df.columns:
        moa_counts = force_df['moa'].fillna('unknown').value_counts()
        for moa, count in moa_counts.head(10).items():
            f.write(f"    {moa}: {count} drugs\n")
    
    f.write("\n" + "-" * 80 + "\n")
    f.write("VALIDATION STATUS\n")
    f.write("-" * 80 + "\n")
    f.write("[OK] Drug force vectors loaded\n")
    f.write("[OK] Visualizations generated\n")
    f.write("[OK] Validation report generated\n\n")
    
    f.write("RECOMMENDATION: Proceed to X4 (Landscape Biology)\n")

log(f"    Saved validation report: X3_validation_report.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

log("\n" + "=" * 80)
log("X3 — DRUG FORCES COMPLETE")
log("=" * 80)
log(f"\nResults saved to: {OUTPUT_DIR}")
log("\nFiles generated:")
log(f"  - Tables/X3_drug_force_vectors.csv")
log(f"  - Figures/X3_drug_landscape_visualization.png")
log(f"  - Figures/X3_drug_force_distribution.png")
log(f"  - Figures/X3_drug_force_top20.png")
if os.path.exists(os.path.join(OUTPUT_DIR, "Figures/X3_drug_class_effects.png")):
    log(f"  - Figures/X3_drug_class_effects.png")
if os.path.exists(os.path.join(OUTPUT_DIR, "Figures/X3_drug_target_effects.png")):
    log(f"  - Figures/X3_drug_target_effects.png")
log(f"  - X3_validation_report.txt")
log("\n" + "=" * 80)

log_file.close()
print(f"\n[OK] X3 COMPLETE! Proceed to X4.")

# ============================================================================
# END OF SCRIPT
# ============================================================================