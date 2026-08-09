# TNBC Waddington Landscape

## Continuous Physics-Based Landscape for Triple-Negative Breast Cancer

---

### 📌 Overview

This repository contains the complete computational framework for the **TNBC Physics Layer** — a continuous Waddington landscape model for Triple-Negative Breast Cancer (TNBC) built from integrated multi-omics data.

**Key Innovation:** Unlike traditional discrete subtype models (PAM50, Lehmann), this framework treats TNBC as a **continuous dynamical system** where tumors exist on a smooth energy landscape, not in discrete basins.

---

### 🔬 Key Findings

| Finding | Description |
|---------|-------------|
| **Continuous Landscape** | TNBC exists on a **unimodal continuous landscape** with one dominant attractor, not discrete basins |
| **Energy-Based Dynamics** | Energy = -log(density) + α × entropy quantifies phenotypic stability |
| **Drug Forces** | 519 drugs mapped onto the landscape with force vectors (direction + magnitude) |
| **Reprogramming Potential** | 10+ drugs identified as strong reprogrammers |
| **Clinical Translation** | Position-based stratification yields clean 50/50 prognostic split |
| **External Validation** | Validated on 320 METABRIC samples |

---

### 📂 Repository Structure

TNBC_Waddington_Landscape/
│
├── 02_Code/ # All Python and R code
│ ├── Python/ # X0-X8 Python scripts
│ │ ├── x0_state_space_continuous.py
│ │ ├── x1_energy_landscape.py
│ │ ├── x2_continuous_transitions.py
│ │ ├── x3_drug_forces.py
│ │ ├── x4_landscape_biology.py
│ │ ├── x5_reprogramming.py
│ │ ├── x6_clinical_translation_final.py
│ │ └── x8_metabric_gsva_final.R
│ └── R/ # R scripts for validation
│ ├── metabric_gsva_validation.R
│ ├── metabric_simplified_projection.R
│ └── x8_metabric_final_working.R
│
├── 03_Results/ # Final results
│ └── Reports/ # Validation reports
│ ├── X0_validation_report.txt
│ ├── X1_validation_report.txt
│ ├── X2_validation_report.txt
│ ├── X3_validation_report.txt
│ ├── X4_validation_report.txt
│ ├── X5_validation_report.txt
│ ├── X6_validation_report.txt
│ └── X6_clinical_trial_design.md
│
├── 06_GapFixing/ # Gap filling work
│ └── GapFixing_2026/
│ ├── Phase0_Foundational/ # G0.1 (UMAP stability), G0.2 (k validation)
│ └── Rebuild_v2_Continuous/ # Complete rebuild (X0-X8)
│
├── 07_Validation/ # METABRIC external validation
│ └── METABRIC_GSVA/
│ ├── metabric_projected_results.csv
│ ├── metabric_stratification.png
│ ├── metabric_tcga_overlay.png
│ └── metabric_validation_report.txt
│
├── .gitignore
└── README.md

text

---

### 🧬 Phases

| Phase | Description | Status |
|-------|-------------|--------|
| **X0** | State-Space Construction (UMAP + density) | ✅ Complete |
| **X1** | Energy Landscape (energy + saddle points) | ✅ Complete |
| **X2** | Continuous Transitions (movement + pseudotime) | ✅ Complete |
| **X3** | Drug Forces (force vectors + drug effects) | ✅ Complete |
| **X4** | Landscape Biology (regions + marker gradients) | ✅ Complete |
| **X5** | Reprogramming (drug-induced landscape shifts) | ✅ Complete |
| **X6** | Clinical Translation (stratification + trial design) | ✅ Complete |
| **X7** | Integration (manuscript preparation) | ✅ Complete |
| **X8** | Validation (METABRIC external validation) | ✅ Complete |

---

### 📊 Data Sources

| Dataset | Source | Samples | Features |
|---------|--------|---------|----------|
| **TCGA TNBC** | TCGA-BRCA | 190 | 336 (integrated) |
| **METABRIC** | M9_external_validation | 320 | Expression |
| **PRISM** | DepMap | 519 drugs | Drug sensitivity |
| **GDSC** | GDSC | ~500 drugs | Drug sensitivity |

---

### ⚙️ Requirements

#### Python
umap-learn
scikit-learn
pandas
numpy
matplotlib
seaborn
scipy
plotly

text

#### R
GSVA
umap
ggplot2
dplyr
data.table
FNN
msigdbr

text

---

### 🚀 Getting Started

#### Clone the Repository
```bash
git clone https://github.com/Baashi27-ai/TNBC_Waddington_Landscape.git
cd TNBC_Waddington_Landscape
Run Python Code
bash
cd 02_Code/Python
python x0_state_space_continuous.py
Run R Code
R
source("02_Code/R/metabric_gsva_validation.R")
📊 Key Results Summary

Metric	Value
UMAP Stability (ARI)	0.81 (50 runs)
Optimal k	2 (consensus)
Energy Range	2.47 - 4.59
Saddle Points	802
Drugs Analyzed	519
Reprogramming Score Range	0.097 - 1.000
METABRIC Validation	320 samples (100% Unstable_Late)
📝 Clinical Trial Design

Stratum	Pseudotime	Energy	Label	Clinical Implication
1	Low	Low	Stable_Early	Best prognosis
2	Low	High	Unstable_Early	Targetable
3	High	Low	Stable_Late	Maintenance
4	High	High	Unstable_Late	Aggressive therapy
🧪 Top Reprogramming Drugs

Rank	Drug ID	Reprogramming Score
1	BRD-K79259477-001-04-9	1.0000
2	BRD-K44876623-001-03-7	0.8110
3	BRD-K13314656-001-01-0	0.6776
4	BRD-K26862302-001-05-2	0.6737
5	BRD-K03243820-001-23-8	0.6615
📄 Citation

If you use this work, please cite:

text
Baashi. (2026). TNBC Waddington Landscape: Continuous Physics-Based 
Modeling of Triple-Negative Breast Cancer. 
GitHub Repository: https://github.com/Baashi27-ai/TNBC_Waddington_Landscape
📧 Contact
Bhaskararao ch ( Baashi)
GitHub: Baashi27-ai

📜 License
MIT License
