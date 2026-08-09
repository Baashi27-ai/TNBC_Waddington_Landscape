# In Vitro Validation Proposal — TNBC Physics Layer

## Objective
Validate top 5 reprogramming drugs from X5 in TNBC cell lines.

## Top 5 Drugs to Test

| Rank | Drug ID | Reprogramming Score | Mechanism (Unknown) |
|------|---------|---------------------|---------------------|
| 1 | BRD-K79259477-001-04-9 | 1.0000 | Unknown |
| 2 | BRD-K44876623-001-03-7 | 0.8110 | Unknown |
| 3 | BRD-K13314656-001-01-0 | 0.6776 | Unknown |
| 4 | BRD-K26862302-001-05-2 | 0.6737 | Unknown |
| 5 | BRD-K03243820-001-23-8 | 0.6615 | Unknown |

## Cell Lines

| Cell Line | Subtype | Characteristics |
|-----------|---------|-----------------|
| MDA-MB-231 | TNBC | Mesenchymal, aggressive |
| HCC1143 | TNBC | Basal-like |
| SUM149 | TNBC | Inflammatory |
| BT-549 | TNBC | Mesenchymal |
| MDA-MB-468 | TNBC | Basal-like |

## Experimental Design

### 1. Viability Assay (Day 1-3)
- **Method**: CellTiter-Glo
- **Concentrations**: 0.01, 0.1, 1, 10, 100 μM
- **Time points**: 24h, 48h, 72h
- **Controls**: DMSO, known cytotoxic drugs

### 2. State Shift Assay (Day 3-7)
- **Markers**:
  - Proliferation: Ki-67
  - EMT: VIM, CDH1
  - Stemness: ALDH1
  - Apoptosis: Caspase-3
- **Method**: Flow cytometry, Western blot
- **Time points**: 48h, 72h, 7d

### 3. Landscape Position Assay (Day 7)
- **Method**: RNA-seq on treated vs untreated cells
- **Analysis**: Project onto UMAP landscape
- **Outcome**: Determine if drug shifts position

## Expected Outcomes

| Outcome | Interpretation |
|---------|----------------|
| Viability decrease + marker shift | Reprogramming with cytotoxicity |
| Marker shift without viability decrease | True reprogramming |
| No marker shift | No effect |
| Movement along landscape | Validates model |

## Timeline

| Week | Activity |
|------|----------|
| 1-2 | Cell culture, dose-finding |
| 3-4 | Viability assays |
| 5-6 | Marker assays |
| 7-8 | RNA-seq |
| 9-10 | Analysis, manuscript |

## Budget Estimate

| Item | Cost |
|------|------|
| Cell lines | $1,000 |
| Reagents | $2,000 |
| Assays | $3,000 |
| RNA-seq | $5,000 |
| **Total** | **$11,000** |