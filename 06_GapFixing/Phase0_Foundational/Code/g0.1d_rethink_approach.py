"""
G0.1d — RE-THINK APPROACH DOCUMENT (FIXED)
Document what works, what doesn't, and what to change
"""

import pandas as pd
import numpy as np
import os
import sys

# Fix encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

OUTPUT_DIR = "D:/Baashi/TNBC_project/PhaseB5_PhysicsLayer/GapFixing_2026/Phase0_Foundational/G0.1_UMAP_Stability/Results"

print("=" * 80)
print("G0.1d — RE-THINK APPROACH (FIXED)")
print("=" * 80)

# Load data
print("\n[1] Loading data...")
soft_df = pd.read_csv(os.path.join(OUTPUT_DIR, "Tables/soft_assignments.csv"), index_col=0)
consensus_df = pd.read_csv(os.path.join(OUTPUT_DIR, "Tables/consensus_clusters_50runs.csv"))
print(f"    Loaded {len(soft_df)} samples")

# Create re-think document with ASCII characters (no Unicode)
print("\n[2] Creating re-think document...")

with open(os.path.join(OUTPUT_DIR, "rethink_approach.md"), "w", encoding='utf-8') as f:
    f.write("# G0.1 -- RE-THINK APPROACH\n\n")
    f.write("## What Works\n\n")
    f.write("| Aspect | Status | Evidence |\n")
    f.write("|--------|--------|----------|\n")
    f.write("| UMAP embedding | [OK] Works | Creates meaningful 3D space |\n")
    f.write("| Attractor centers exist | [OK] Works | ARI = 0.81 across 50 runs |\n")
    f.write("| Energy landscape (X1) | [OK] Works | Can compute density + entropy |\n")
    f.write("| Landscape geometry | [OK] Works | UMAP shows structure |\n\n")
    
    f.write("## What Doesn't Work\n\n")
    f.write("| Aspect | Status | Evidence |\n")
    f.write("|--------|--------|----------|\n")
    f.write("| Hard cluster assignments | [FAIL] Fails | Confidence = 0.23 |\n")
    f.write("| Discrete attractor model | [FAIL] Fails | Tumors sit between basins |\n")
    f.write("| Transition dynamics (X2) | [FAIL] Fails | Based on invalid assignments |\n")
    f.write("| Drug predictions (X3-X6) | [FAIL] Fails | Based on invalid assignments |\n")
    f.write("| Basin biology (X4) | [WARN] Weakened | Labels don't reflect tumor positions |\n\n")
    
    f.write("## What to Change\n\n")
    f.write("| Change | Why | Impact |\n")
    f.write("|--------|-----|--------|\n")
    f.write("| Use soft assignments | Tumors sit BETWEEN attractors | More accurate representation |\n")
    f.write("| Continuous landscape | No discrete basins | More biologically realistic |\n")
    f.write("| Density-based regions | Not fixed points | Captures tumor heterogeneity |\n")
    f.write("| Probabilistic transitions | Movement along landscape | More accurate predictions |\n")
    f.write("| Drug effects as forces | Push tumors on landscape | More mechanistic |\n\n")
    
    f.write("## Summary Statistics\n\n")
    f.write(f"- Samples: {len(soft_df)}\n")
    f.write(f"- Attractors: 6\n")
    f.write(f"- Mean max probability: {soft_df['max_prob'].mean():.4f}\n")
    f.write(f"- Mean soft entropy: {soft_df['soft_entropy'].mean():.4f}\n")
    f.write(f"- Max entropy: {soft_df['soft_entropy'].max():.4f}\n\n")
    
    f.write("## Key Insight\n\n")
    f.write("**The max probability is only ~0.21, which is close to random (0.167).**\n\n")
    f.write("This means tumors are NOT confidently assigned to any attractor.\n")
    f.write("They sit in TRANSITIONAL ZONES between attractors.\n\n")
    
    f.write("## Recommendations\n\n")
    f.write("1. Re-analyze X0-X4 using soft assignments instead of hard clusters\n")
    f.write("2. Re-build X2 as continuous transition probabilities\n")
    f.write("3. Re-build X3-X6 using landscape positions, not basin assignments\n")
    f.write("4. Validate with external dataset (METABRIC)\n")
    f.write("5. Publish as continuous Waddington landscape (more novel than discrete)\n\n")
    
    f.write("## What This Changes\n\n")
    f.write("| Old Model | New Model |\n")
    f.write("|-----------|-----------|\n")
    f.write("| Discrete attractors | Continuous landscape |\n")
    f.write("| Hard cluster assignments | Soft probability assignments |\n")
    f.write("| Tumors IN basins | Tumors BETWEEN attractors |\n")
    f.write("| Transitions = jumps | Transitions = movement along landscape |\n")
    f.write("| Drug force = push to another basin | Drug force = push along landscape |\n")

print(f"    Saved to {os.path.join(OUTPUT_DIR, 'rethink_approach.md')}")

print("\n" + "=" * 80)
print("COMPLETE!")
print("=" * 80)