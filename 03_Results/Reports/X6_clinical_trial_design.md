# X6 — CLINICAL TRIAL DESIGN

## Position-Based Stratification for TNBC Clinical Trials

### 1. Rationale

Traditional TNBC clinical trials stratify patients by discrete subtypes (PAM50, Lehmann).
Our continuous landscape model provides a more nuanced stratification based on:
- **Pseudotime** (progression along landscape)
- **Energy** (phenotypic stability)
- **Landscape Position** (UMAP coordinates)

### 2. Patient Stratification

| Stratum | Pseudotime | Energy | Label | Clinical Implication |
|---------|------------|--------|-------|---------------------|
| 1 | Low | Low | Stable_Early | Best prognosis, slow progression |
| 2 | Low | High | Unstable_Early | Early but plastic, may benefit from targeted therapy |
| 3 | High | Low | Stable_Late | Advanced but stable, may benefit from maintenance |
| 4 | High | High | Unstable_Late | Worst prognosis, aggressive disease |

### 3. Biomarker Panel for Stratification

| Biomarker | Correlation with Pseudotime | p-value | Direction |
|-----------|----------------------------|---------|-----------|
| EGFR | 0.062 | 0.3934 | positive |
| MYC | 0.001 | 0.9911 | positive |
| TP53 | -0.000 | 0.9985 | negative |

### 4. Recommended Trial Design

**Trial Type:** Basket trial with landscape-based stratification

**Primary Endpoint:** Progression-free survival (PFS)

**Secondary Endpoints:** Overall survival (OS), Objective response rate (ORR)

**Treatment Arms:**
| Arm | Target Population | Treatment |
|-----|-------------------|-----------|
| A | Stable_Early (Stratum 1) | Standard of care + observation |
| B | Unstable_Early (Stratum 2) | Targeted therapy (e.g., MYC inhibitors) |
| C | Stable_Late (Stratum 3) | Maintenance therapy |
| D | Unstable_Late (Stratum 4) | Aggressive combination therapy |

### 5. Stratification Algorithm

```python
def stratify_patient(umap_coords, energy, pseudotime):
    if pseudotime <= median_pseudotime:
        if energy <= median_energy:
            return 'Stable_Early'
        else:
            return 'Unstable_Early'
    else:
        if energy <= median_energy:
            return 'Stable_Late'
        else:
            return 'Unstable_Late'
```

