# ============================================================================
# METABRIC GSVA VALIDATION — FIXED (No GMT Download Required)
# TNBC Physics Layer v2.0
# ============================================================================

# Clear environment
rm(list = ls())

# ============================================================================
# STEP 1: Install & Load Packages
# ============================================================================

# Install if missing
packages <- c("GSVA", "GSEABase", "umap", "ggplot2", "dplyr", "FNN", "data.table")
new_packages <- packages[!(packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) install.packages(new_packages)

# Load all packages
library(GSVA)
library(GSEABase)
library(umap)
library(ggplot2)
library(dplyr)
library(FNN)
library(data.table)

cat("All packages loaded successfully!\n")

# ============================================================================
# STEP 2: Set Paths
# ============================================================================

project_root <- "D:/Baashi/TNBC_project"

# Input files
metabric_expr_file <- file.path(project_root, "M9_external_validation/inputs/METABRIC_TNBC_expression.tsv")
metabric_clinical_file <- file.path(project_root, "M9_external_validation/inputs/METABRIC_TNBC_clinical_with_survival.tsv")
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
# STEP 4: ALTERNATIVE — Use Gene Set from MSigDB Package or Local File
# ============================================================================

cat("\n[2] Loading Hallmark gene sets...\n")

# Method 1: Try to use msigdbr package (if available)
if (!require(msigdbr)) install.packages("msigdbr")
library(msigdbr)

# Get Hallmark gene sets from msigdbr
hallmark_genesets <- msigdbr(species = "Homo sapiens", category = "H", subcategory = NULL)
hallmark_list <- split(hallmark_genesets$gene_symbol, hallmark_genesets$gs_name)
cat("Loaded", length(hallmark_list), "Hallmark gene sets from msigdbr\n")

# Convert to GeneSetCollection
hallmark_sets <- GeneSetCollection(
  mapply(function(genes, name) {
    GeneSet(genes, setName = name)
  }, hallmark_list, names(hallmark_list))
)

cat("GeneSetCollection created with", length(hallmark_sets), "sets\n")

# ============================================================================
# STEP 5: Run GSVA on METABRIC
# ============================================================================

cat("\n[3] Running GSVA on METABRIC (this may take a few minutes)...\n")

# Prepare expression matrix
expr_matrix <- as.matrix(metabric_expr_t)

# Run GSVA (ssGSEA method)
hallmark_scores <- gsva(
  expr = expr_matrix,
  gset.idx.list = hallmark_sets,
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
# STEP 6: Load TCGA Hallmark Scores (Reference)
# ============================================================================

cat("\n[4] Loading TCGA Hallmark scores...\n")

tcga_hallmark <- fread(tcga_hallmark_file, sep = "\t", header = TRUE, data.table = FALSE)
rownames(tcga_hallmark) <- tcga_hallmark[,1]
tcga_hallmark <- tcga_hallmark[,-1]
cat("TCGA Hallmark scores:", dim(tcga_hallmark), "\n")

# ============================================================================
# STEP 7: Align Features
# ============================================================================

cat("\n[5] Aligning features...\n")

# Get common Hallmark pathways
common_pathways <- intersect(rownames(hallmark_scores), colnames(tcga_hallmark))
cat("Common pathways:", length(common_pathways), "\n")

# Align both datasets
tcga_aligned <- tcga_hallmark[, common_pathways]
metabric_aligned <- t(hallmark_scores[common_pathways, ])  # samples x pathways

cat("TCGA aligned:", dim(tcga_aligned), "\n")
cat("METABRIC aligned:", dim(metabric_aligned), "\n")

# ============================================================================
# STEP 8: Train UMAP on TCGA
# ============================================================================

cat("\n[6] Training UMAP on TCGA...\n")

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
# STEP 9: Project METABRIC
# ============================================================================

cat("\n[7] Projecting METABRIC onto TCGA landscape...\n")

# Use the trained UMAP model to project METABRIC
metabric_projection <- predict(umap_model, metabric_aligned)
colnames(metabric_projection) <- c("UMAP1", "UMAP2", "UMAP3")
rownames(metabric_projection) <- rownames(metabric_aligned)

cat("METABRIC projected:", dim(metabric_projection), "\n")

# ============================================================================
# STEP 10: Load TCGA Properties
# ============================================================================

cat("\n[8] Loading TCGA properties...\n")

# Load pseudotime
pseudotime_df <- fread(tcga_properties_file, header = TRUE, data.table = FALSE)
tcga_pseudotime <- pseudotime_df$pseudotime

# Load energy
energy_file <- file.path(project_root, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X1_EnergyLandscape/Results/Tables/X1_energy_per_sample.csv")
energy_df <- fread(energy_file, header = TRUE, data.table = FALSE)
tcga_energy <- energy_df$energy

# Load regions
region_file <- file.path(project_root, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X4_LandscapeBiology/Results/Tables/X4_region_assignment.csv")
region_df <- fread(region_file, header = TRUE, data.table = FALSE)
tcga_regions <- region_df$region

cat("Loaded TCGA properties\n")

# ============================================================================
# STEP 11: Assign METABRIC Properties
# ============================================================================

cat("\n[9] Assigning properties to METABRIC samples...\n")

# Find nearest TCGA sample for each METABRIC sample
nearest_idx <- knn.index(tcga_umap, metabric_projection, k = 1)

# Assign properties
metabric_pseudotime <- tcga_pseudotime[nearest_idx]
metabric_energy <- tcga_energy[nearest_idx]
metabric_regions <- tcga_regions[nearest_idx]

# ============================================================================
# STEP 12: Create Final Results
# ============================================================================

cat("\n[10] Creating final results...\n")

metabric_results <- data.frame(
  sample_id = rownames(metabric_projection),
  UMAP1 = metabric_projection[,1],
  UMAP2 = metabric_projection[,2],
  UMAP3 = metabric_projection[,3],
  pseudotime = metabric_pseudotime,
  energy = metabric_energy,
  region = metabric_regions
)

# Save results
results_file <- file.path(output_dir, "metabric_projected_results.csv")
write.csv(metabric_results, results_file, row.names = FALSE)
cat("Saved METABRIC results to:", results_file, "\n")

# ============================================================================
# STEP 13: Generate Validation Report
# ============================================================================

cat("\n[11] Generating validation report...\n")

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

# Define strata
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
# STEP 14: Generate Visualizations
# ============================================================================

cat("\n[12] Generating visualizations...\n")

# TCGA + METABRIC overlay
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

# METABRIC stratification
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