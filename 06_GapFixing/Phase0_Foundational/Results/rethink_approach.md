# G0.1 -- RE-THINK APPROACH

## What Works

| Aspect | Status | Evidence |
|--------|--------|----------|
| UMAP embedding | [OK] Works | Creates meaningful 3D space |
| Attractor centers exist | [OK] Works | ARI = 0.81 across 50 runs |
| Energy landscape (X1) | [OK] Works | Can compute density + entropy |
| Landscape geometry | [OK] Works | UMAP shows structure |

## What Doesn't Work

| Aspect | Status | Evidence |
|--------|--------|----------|
| Hard cluster assignments | [FAIL] Fails | Confidence = 0.23 |
| Discrete attractor model | [FAIL] Fails | Tumors sit between basins |
| Transition dynamics (X2) | [FAIL] Fails | Based on invalid assignments |
| Drug predictions (X3-X6) | [FAIL] Fails | Based on invalid assignments |
| Basin biology (X4) | [WARN] Weakened | Labels don't reflect tumor positions |

## What to Change

| Change | Why | Impact |
|--------|-----|--------|
| Use soft assignments | Tumors sit BETWEEN attractors | More accurate representation |
| Continuous landscape | No discrete basins | More biologically realistic |
| Density-based regions | Not fixed points | Captures tumor heterogeneity |
| Probabilistic transitions | Movement along landscape | More accurate predictions |
| Drug effects as forces | Push tumors on landscape | More mechanistic |

## Summary Statistics

- Samples: 190
- Attractors: 6
- Mean max probability: 0.2078
- Mean soft entropy: 1.7760
- Max entropy: 1.7867

## Key Insight

**The max probability is only ~0.21, which is close to random (0.167).**

This means tumors are NOT confidently assigned to any attractor.
They sit in TRANSITIONAL ZONES between attractors.

## Recommendations

1. Re-analyze X0-X4 using soft assignments instead of hard clusters
2. Re-build X2 as continuous transition probabilities
3. Re-build X3-X6 using landscape positions, not basin assignments
4. Validate with external dataset (METABRIC)
5. Publish as continuous Waddington landscape (more novel than discrete)

## What This Changes

| Old Model | New Model |
|-----------|-----------|
| Discrete attractors | Continuous landscape |
| Hard cluster assignments | Soft probability assignments |
| Tumors IN basins | Tumors BETWEEN attractors |
| Transitions = jumps | Transitions = movement along landscape |
| Drug force = push to another basin | Drug force = push along landscape |
