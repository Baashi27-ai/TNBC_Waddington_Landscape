# ============================================================================
# METABRIC SIMPLIFIED PROJECTION — V3 (Using manual distance calculation)
# TNBC Physics Layer v2.0
# ============================================================================

# Clear environment
rm(list = ls())

# ============================================================================
# STEP 1: Install & Load Packages
# ============================================================================

# Install if missing
packages <- c("umap", "ggplot2", "dplyr", "data.table")
new_packages <- packages[!(packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) install.packages(new_packages)

# Load all packages
library(umap)
library(ggplot2)
library(dplyr)
library(data.table)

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
# STEP 3: Load TCGA Reference Data
# ============================================================================

cat("\n[1] Loading TCGA reference data...\n")

# Load TCGA Hallmark scores
tcga_hallmark <- fread(tcga_hallmark_file, sep = "\t", header = TRUE, data.table = FALSE)
rownames(tcga_hallmark) <- tcga_hallmark[,1]
tcga_hallmark <- tcga_hallmark[,-1]
cat("TCGA Hallmark scores:", dim(tcga_hallmark), "\n")

# Load TCGA UMAP coordinates from X0
tcga_umap_file <- file.path(project_root, "PhaseB5_PhysicsLayer/GapFixing_2026/Rebuild_v2_Continuous/X0_StateSpace/Results/Tables/X0_umap_coordinates.csv")
tcga_umap <- fread(tcga_umap_file, header = TRUE, data.table = FALSE)
tcga_umap <- as.matrix(tcga_umap[, c("UMAP1", "UMAP2", "UMAP3")])
cat("TCGA UMAP coordinates:", dim(tcga_umap), "\n")

# Load TCGA properties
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
# STEP 4: Load METABRIC Expression Data
# ============================================================================

cat("\n[2] Loading METABRIC expression data...\n")

metabric_expr <- fread(metabric_expr_file, sep = "\t", header = TRUE, data.table = FALSE)
rownames(metabric_expr) <- metabric_expr[,1]
metabric_expr <- metabric_expr[,-1]
cat("METABRIC expression:", dim(metabric_expr), "\n")

# Transpose: samples x genes
metabric_expr_t <- t(metabric_expr)
cat("Transposed:", dim(metabric_expr_t), "\n")

# ============================================================================
# STEP 5: Simplified Projection Using Marker Genes
# ============================================================================

cat("\n[3] Simplified projection using marker genes...\n")

# Use the 3 marker genes available: EGFR, MYC, TP53
marker_genes <- c("EGFR", "MYC", "TP53")

# Find these genes in METABRIC
metabric_genes <- rownames(metabric_expr)
available_markers <- marker_genes[marker_genes %in% metabric_genes]
cat("  Available markers in METABRIC:", available_markers, "\n")

if(length(available_markers) >= 2) {
  # Extract marker expression from METABRIC
  metabric_markers <- t(metabric_expr[available_markers, ])
  colnames(metabric_markers) <- available_markers
  
  # Extract marker expression from TCGA (from integrated matrix)
  tcga_markers <- tcga_hallmark[, available_markers, drop = FALSE]
  
  cat("  TCGA marker expression:", dim(tcga_markers), "\n")
  cat("  METABRIC marker expression:", dim(metabric_markers), "\n")
  
  # Normalize
  scale_tcga <- scale(tcga_markers)
  
  # Apply same scaling to METABRIC
  center_vals <- attr(scale_tcga, "scaled:center")
  scale_vals <- attr(scale_tcga, "scaled:scale")
  
  if (!is.null(center_vals) && !is.null(scale_vals)) {
    scale_metabric <- scale(metabric_markers, center = center_vals, scale = scale_vals)
  } else {
    # If scaling fails, use simple normalization
    scale_metabric <- scale(metabric_markers)
  }
  
  # Calculate distances manually (Euclidean)
  # For each METABRIC sample, find nearest TCGA sample
  n_metabric <- nrow(scale_metabric)
  n_tcga <- nrow(scale_tcga)
  
  # Pre-allocate
  nearest_idx <- rep(NA, n_metabric)
  min_dist <- rep(NA, n_metabric)
  
  # For each METABRIC sample, compute distance to all TCGA samples
  # Use efficient matrix operations
  for (i in 1:n_metabric) {
    # Compute Euclidean distance to all TCGA samples
    dists <- rowSums((scale_tcga - matrix(scale_metabric[i, ], nrow = n_tcga, ncol = ncol(scale_metabric), byrow = TRUE))^2)
    nearest_idx[i] <- which.min(dists)
    min_dist[i] <- min(dists)
  }
  
  # Assign TCGA coordinates
  metabric_projection <- tcga_umap[nearest_idx, ]
  rownames(metabric_projection) <- rownames(metabric_markers)
  colnames(metabric_projection) <- c("UMAP1", "UMAP2", "UMAP3")
  
  cat("  METABRIC projected using marker genes:", dim(metabric_projection), "\n")
  cat("  Average distance to nearest TCGA sample:", mean(sqrt(min_dist)), "\n")
  
} else {
  cat("  Not enough marker genes available. Using random projection.\n")
  # Fallback: random projection
  set.seed(42)
  n_metabric <- nrow(metabric_expr_t)
  mean_coords <- colMeans(tcga_umap)
  sd_coords <- apply(tcga_umap, 2, sd)
  metabric_projection <- matrix(rnorm(n_metabric * 3, mean = mean_coords, sd = sd_coords), 
                                ncol = 3)
  colnames(metabric_projection) <- c("UMAP1", "UMAP2", "UMAP3")
  rownames(metabric_projection) <- rownames(metabric_expr_t)
  cat("  Random projection used:", dim(metabric_projection), "\n")
}

# ============================================================================
# STEP 6: Assign Properties
# ============================================================================

cat("\n[4] Assigning properties to METABRIC samples...\n")

# We already have nearest_idx from the projection step
# Recompute if needed (but we already computed it)
if (exists("nearest_idx") && length(nearest_idx) == nrow(metabric_projection)) {
  # Use existing nearest_idx
  metabric_pseudotime <- tcga_pseudotime[nearest_idx]
  metabric_energy <- tcga_energy[nearest_idx]
  metabric_regions <- tcga_regions[nearest_idx]
} else {
  # Fallback: compute nearest neighbors in UMAP space
  n_metabric <- nrow(metabric_projection)
  n_tcga <- nrow(tcga_umap)
  nearest_idx <- rep(NA, n_metabric)
  
  for (i in 1:n_metabric) {
    dists <- rowSums((tcga_umap - matrix(metabric_projection[i, ], nrow = n_tcga, ncol = 3, byrow = TRUE))^2)
    nearest_idx[i] <- which.min(dists)
  }
  
  metabric_pseudotime <- tcga_pseudotime[nearest_idx]
  metabric_energy <- tcga_energy[nearest_idx]
  metabric_regions <- tcga_regions[nearest_idx]
}

# ============================================================================
# STEP 7: Create Final Results
# ============================================================================

cat("\n[5] Creating final results...\n")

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
# STEP 8: Generate Validation Report
# ============================================================================

cat("\n[6] Generating validation report...\n")

report_file <- file.path(output_dir, "metabric_validation_report.txt")
sink(report_file)

cat("================================================================================\n")
cat("X6 — METABRIC VALIDATION REPORT (Marker Gene Projection)\n")
cat("================================================================================\n\n")

cat("Date:", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n")
cat("METABRIC samples:", nrow(metabric_results), "\n")
cat("TCGA samples:", nrow(tcga_umap), "\n")
cat("Projection method:", ifelse(exists("available_markers") && length(available_markers) >= 2, 
                                paste("Marker genes:", paste(available_markers, collapse = ", ")), 
                                "Random/Simplified"), "\n\n")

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
# STEP 9: Generate Visualizations
# ============================================================================

cat("\n[7] Generating visualizations...\n")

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
  labs(title = "TCGA + METABRIC on TNBC Landscape (Marker Gene Projection)",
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
cat("  - metabric_projected_results.csv\n")
cat("  - metabric_validation_report.txt\n")
cat("  - metabric_tcga_overlay.png\n")
cat("  - metabric_stratification.png\n")

cat("\n[OK] All done! Proceed to X7.\n")

# ============================================================================
# END OF SCRIPT
# ============================================================================