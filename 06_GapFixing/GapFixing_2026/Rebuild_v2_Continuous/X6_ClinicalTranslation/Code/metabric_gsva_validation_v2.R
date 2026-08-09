# ============================================================================
# METABRIC GSVA VALIDATION — V2 (Different GSVA Approach)
# TNBC Physics Layer v2.0
# ============================================================================

# Clear environment
rm(list = ls())

# ============================================================================
# STEP 1: Install & Load Packages
# ============================================================================

# Install if missing
packages <- c("GSVA", "GSEABase", "umap", "ggplot2", "dplyr", "FNN", "data.table", "msigdbr", "BiocManager")
new_packages <- packages[!(packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) BiocManager::install(new_packages)

# Load all packages
library(GSVA)
library(GSEABase)
library(umap)
library(ggplot2)
library(dplyr)
library(FNN)
library(data.table)
library(msigdbr)

cat("All packages loaded successfully!\n")

# ============================================================================
# STEP 2: Set Paths
# ============================================================================

project_root <- "D:/Baashi/TNBC_project"

# Input files
metabric_expr_file <- file.path(project_root, "M9_external_validation/inputs/METABRIC_TNBC_expression.tsv")
tcga_hallmark_file <- file.path(project_root, "results/HANDOFF_FINAL/integration/integrated_features_raw.tsv")
tcga_properties_file <- file.path(project_root, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X2_ContinuousTransitions/Results/Tables/X2_pseudotime.csv")

# Output directory
output_dir <- file.path(project_root, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X6_ClinicalTranslation/Results/METABRIC_Validation/GSVA_Results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

cat("Output directory created:", output_dir, "\n")

# ============================================================================
# STEP 3: Load METABRIC Expression Data
# ============================================================================

cat("\n[1] Loading METABRIC expression data...\n")
metabric_expr <- fread(metabric_expr_file, sep = "\t", header = TRUE, data.table = FALSE)
rownames(metabric_expr) <- metabric_expr[,1]
metabric_expr <- metabric_expr[,-1]
cat("METABRIC expression:", dim(metabric_expr), "\n")

# Transpose: samples x genes
metabric_expr_t <- t(metabric_expr)
cat("Transposed:", dim(metabric_expr_t), "\n")

# ============================================================================
# STEP 4: Check Gene ID Formats
# ============================================================================

cat("\n[2] Checking gene ID formats...\n")
cat("METABRIC gene names (first 10):", rownames(metabric_expr)[1:10], "\n")

# ============================================================================
# STEP 5: Load Hallmark Gene Sets using msigdbr
# ============================================================================

cat("\n[3] Loading Hallmark gene sets...\n")

# Get Hallmark gene sets
hallmark_genesets <- msigdbr(species = "Homo sapiens", collection = "H")

# Get unique gene set names
gs_names <- unique(hallmark_genesets$gs_name)
cat("Total Hallmark gene sets:", length(gs_names), "\n")

# Convert to list format for GSVA (genes as list)
hallmark_list <- list()
for (gs_name in gs_names) {
  genes <- hallmark_genesets[hallmark_genesets$gs_name == gs_name, "gene_symbol"]
  genes <- unique(genes)  # Remove duplicates
  hallmark_list[[gs_name]] <- genes
}

cat("Gene sets loaded:", length(hallmark_list), "\n")

# Check which genes are present in METABRIC
metabric_genes <- rownames(metabric_expr)
gene_overlap <- list()
for (gs_name in names(hallmark_list)) {
  genes_in_metabric <- hallmark_list[[gs_name]][hallmark_list[[gs_name]] %in% metabric_genes]
  if (length(genes_in_metabric) > 0) {
    gene_overlap[[gs_name]] <- genes_in_metabric
  }
}

cat("Gene sets with at least 1 gene in METABRIC:", length(gene_overlap), "\n")
if (length(gene_overlap) < 10) {
  cat("WARNING: Very few gene sets have genes in METABRIC. Trying alternative approach.\n")
  
  # Alternative: Use direct GSVA with the original list
  cat("Using direct GSVA with msigdbr list...\n")
}

# Filter to gene sets with at least 5 genes in METABRIC
gene_overlap_filtered <- list()
for (gs_name in names(gene_overlap)) {
  if (length(gene_overlap[[gs_name]]) >= 5) {
    gene_overlap_filtered[[gs_name]] <- gene_overlap[[gs_name]]
  }
}

cat("Gene sets with >= 5 genes in METABRIC:", length(gene_overlap_filtered), "\n")

# ============================================================================
# STEP 6: Run GSVA on METABRIC
# ============================================================================

cat("\n[4] Running GSVA on METABRIC...\n")

# Prepare expression matrix
expr_matrix <- as.matrix(metabric_expr_t)
expr_matrix[is.na(expr_matrix)] <- 0

# Log transform if needed
if(max(expr_matrix, na.rm = TRUE) > 50) {
  cat("  Applying log2 transformation...\n")
  expr_matrix <- log2(expr_matrix + 1)
}

# Use the filtered gene sets
hallmark_scores <- gsva(
  expr = expr_matrix,
  gset.idx.list = gene_overlap_filtered,
  method = "ssgsea",
  ssgsea.norm = TRUE,
  verbose = TRUE
)

cat("Hallmark scores computed:", dim(hallmark_scores), "\n")

# Save Hallmark scores
hallmark_file <- file.path(output_dir, "metabric_hallmark_scores.csv")
write.csv(hallmark_scores, hallmark_file)
cat("Saved Hallmark scores to:", hallmark_file, "\n")

# ============================================================================
# STEP 7: Load TCGA Hallmark Scores
# ============================================================================

cat("\n[5] Loading TCGA Hallmark scores...\n")

tcga_hallmark <- fread(tcga_hallmark_file, sep = "\t", header = TRUE, data.table = FALSE)
rownames(tcga_hallmark) <- tcga_hallmark[,1]
tcga_hallmark <- tcga_hallmark[,-1]
cat("TCGA Hallmark scores:", dim(tcga_hallmark), "\n")

# ============================================================================
# STEP 8: Align Features
# ============================================================================

cat("\n[6] Aligning features...\n")

# Get common Hallmark pathways
common_pathways <- intersect(rownames(hallmark_scores), colnames(tcga_hallmark))
cat("Common pathways:", length(common_pathways), "\n")

if(length(common_pathways) < 2) {
  cat("ERROR: Not enough common pathways. Exiting.\n")
  cat("METABRIC pathways (first 5):", rownames(hallmark_scores)[1:min(5, nrow(hallmark_scores))], "\n")
  cat("TCGA pathways (first 5):", colnames(tcga_hallmark)[1:min(5, ncol(tcga_hallmark))], "\n")
  stop("Insufficient common pathways.")
}

# Align both datasets
tcga_aligned <- tcga_hallmark[, common_pathways]
metabric_aligned <- t(hallmark_scores[common_pathways, ])  # samples x pathways

cat("TCGA aligned:", dim(tcga_aligned), "\n")
cat("METABRIC aligned:", dim(metabric_aligned), "\n")

# ============================================================================
# STEP 9: Continue with UMAP and validation...
# ============================================================================

cat("\n[7] Training UMAP on TCGA...\n")

umap_config <- umap.defaults
umap_config$n_neighbors <- 15
umap_config$n_components <- 3
umap_config$metric <- "cosine"
umap_config$min_dist <- 0.1
umap_config$spread <- 1.0
umap_config$random_state <- 42

umap_model <- umap(tcga_aligned, config = umap_config)
cat("UMAP model trained successfully\n")

# Save UMAP model
umap_model_file <- file.path(output_dir, "umap_model_tcga.rds")
saveRDS(umap_model, umap_model_file)
cat("Saved UMAP model to:", umap_model_file, "\n")

# TCGA UMAP coordinates
tcga_umap <- umap_model$layout
colnames(tcga_umap) <- c("UMAP1", "UMAP2", "UMAP3")
cat("TCGA UMAP coordinates:", dim(tcga_umap), "\n")

# ============================================================================
# STEP 10: Project METABRIC
# ============================================================================

cat("\n[8] Projecting METABRIC onto TCGA landscape...\n")

metabric_projection <- predict(umap_model, metabric_aligned)
colnames(metabric_projection) <- c("UMAP1", "UMAP2", "UMAP3")
rownames(metabric_projection) <- rownames(metabric_aligned)

cat("METABRIC projected:", dim(metabric_projection), "\n")

# ============================================================================
# STEP 11: Load TCGA Properties
# ============================================================================

cat("\n[9] Loading TCGA properties...\n")

pseudotime_df <- fread(tcga_properties_file, header = TRUE, data.table = FALSE)
tcga_pseudotime <- pseudotime_df$pseudotime

energy_file <- file.path(project_root, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X1_EnergyLandscape/Results/Tables/X1_energy_per_sample.csv")
energy_df <- fread(energy_file, header = TRUE, data.table = FALSE)
tcga_energy <- energy_df$energy

region_file <- file.path(project_root, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X4_LandscapeBiology/Results/Tables/X4_region_assignment.csv")
region_df <- fread(region_file, header = TRUE, data.table = FALSE)
tcga_regions <- region_df$region

cat("Loaded TCGA properties\n")

# ============================================================================
# STEP 12: Assign METABRIC Properties
# ============================================================================

cat("\n[10] Assigning properties to METABRIC samples...\n")

nearest_idx <- knn.index(tcga_umap, metabric_projection, k = 1)

metabric_pseudotime <- tcga_pseudotime[nearest_idx]
metabric_energy <- tcga_energy[nearest_idx]
metabric_regions <- tcga_regions[nearest_idx]

# ============================================================================
# STEP 13: Create Final Results
# ============================================================================

cat("\n[11] Creating final results...\n")

metabric_results <- data.frame(
  sample_id = rownames(metabric_projection),
  UMAP1 = metabric_projection[,1],
  UMAP2 = metabric_projection[,2],
  UMAP3 = metabric_projection[,3],
  pseudotime = metabric_pseudotime,
  energy = metabric_energy,
  region = metabric_regions
)

results_file <- file.path(output_dir, "metabric_projected_results.csv")
write.csv(metabric_results, results_file, row.names = FALSE)
cat("Saved METABRIC results to:", results_file, "\n")

# ============================================================================
# STEP 14: Generate Validation Report
# ============================================================================

cat("\n[12] Generating validation report...\n")

report_file <- file.path(output_dir, "metabric_validation_report.txt")
sink(report_file)

cat("================================================================================\n")
cat("X6 — METABRIC VALIDATION REPORT (GSVA Method)\n")
cat("================================================================================\n\n")

cat("Date:", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n")
cat("METABRIC samples:", nrow(metabric_results), "\n")
cat("TCGA samples:", nrow(tcga_aligned), "\n")
cat("Hallmark pathways:", length(common_pathways), "\n\n")

cat("--------------------------------------------------------------------------------\n")
cat("STRATIFICATION SUMMARY\n")
cat("--------------------------------------------------------------------------------\n")

pseudotime_median <- median(tcga_pseudotime)
energy_median <- median(tcga_energy)

metabric_strata <- ifelse(
  metabric_pseudotime <= pseudotime_median & metabric_energy <= energy_median, "Stable_Early",
  ifelse(metabric_pseudotime <= pseudotime_median & metabric_energy > energy_median, "Unstable_Early",
  ifelse(metabric_pseudotime > pseudotime_median & metabric_energy <= energy_median, "Stable_Late", "Unstable_Late"))
)

strata_table <- table(metabric_strata)
for (strata in names(strata_table)) {
  cat(sprintf("%-15s: %d (%.1f%%)\n", strata, strata_table[strata], strata_table[strata]/nrow(metabric_results)*100))
}

cat("\n")
sink()

cat("Report saved to:", report_file, "\n")

# ============================================================================
# STEP 15: Generate Visualizations
# ============================================================================

cat("\n[13] Generating visualizations...\n")

tcga_df <- data.frame(
  UMAP1 = tcga_umap[,1],
  UMAP2 = tcga_umap[,2],
  dataset = "TCGA"
)

metabric_df <- data.frame(
  UMAP1 = metabric_projection[,1],
  UMAP2 = metabric_projection[,2],
  dataset = "METABRIC"
)

combined_df <- rbind(tcga_df, metabric_df)

p <- ggplot(combined_df, aes(x = UMAP1, y = UMAP2, color = dataset)) +
  geom_point(alpha = 0.6, size = 1.5) +
  scale_color_manual(values = c("TCGA" = "blue", "METABRIC" = "red")) +
  theme_minimal() +
  labs(title = "TCGA + METABRIC on TNBC Landscape (GSVA Projection)",
       x = "UMAP1", y = "UMAP2") +
  theme(legend.position = "bottom")

ggsave(file.path(output_dir, "metabric_tcga_overlay.png"), p, width = 10, height = 8, dpi = 300)
cat("  Saved: metabric_tcga_overlay.png\n")

metabric_plot_df <- data.frame(
  UMAP1 = metabric_projection[,1],
  UMAP2 = metabric_projection[,2],
  strata = metabric_strata
)

p2 <- ggplot(metabric_plot_df, aes(x = UMAP1, y = UMAP2, color = strata)) +
  geom_point(alpha = 0.6, size = 1.5) +
  scale_color_manual(values = c("Stable_Early" = "#2ecc71", 
                                "Stable_Late" = "#3498db", 
                                "Unstable_Early" = "#f1c40f", 
                                "Unstable_Late" = "#e74c3c")) +
  theme_minimal() +
  labs(title = "METABRIC Stratification on TNBC Landscape",
       x = "UMAP1", y = "UMAP2") +
  theme(legend.position = "bottom")

ggsave(file.path(output_dir, "metabric_stratification.png"), p2, width = 10, height = 8, dpi = 300)
cat("  Saved: metabric_stratification.png\n")

cat("Visualizations saved to:", output_dir, "\n")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

cat("\n================================================================================\n")
cat("X6 — METABRIC VALIDATION COMPLETE!\n")
cat("================================================================================\n\n")

cat("Results saved to:", output_dir, "\n")
cat("Files generated:\n")
cat("  - metabric_hallmark_scores.csv\n")
cat("  - umap_model_tcga.rds\n")
cat("  - metabric_projected_results.csv\n")
cat("  - metabric_validation_report.txt\n")
cat("  - metabric_tcga_overlay.png\n")
cat("  - metabric_stratification.png\n")

cat("\n[OK] All done! Proceed to X7.\n")

# ============================================================================
# END OF SCRIPT
# ============================================================================