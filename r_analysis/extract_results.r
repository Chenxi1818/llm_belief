# Fit the three main models for every LLM and write one summary table.
#
#   cd r_analysis && Rscript extract_results.r                 # all models
#   cd r_analysis && Rscript extract_results.r gpt-4.1 gpt-4.1-nano
#
# Output: summary_results.csv
# A "(rev)" mark means the effect goes the opposite way to humans
# (humans pick binary / directional / believes more often in the non-epistemic condition).

source("helpers.R")

args   <- commandArgs(trailingOnly = TRUE)
models <- if (length(args) > 0) args else ALL_MODELS

DVS <- c(binary = "binary", dir = "directional", believes = "believes")

results <- list()
for (m in models) {
  cat("\n====", m, "====\n")
  df  <- load_decoded(m)
  row <- list(model = m)

  for (short in names(DVS)) {
    dv     <- DVS[[short]]
    p      <- get_condition_p(fit_dv(df, dv))
    p_epi  <- prop_positive(df, dv, "epistemic")
    p_nepi <- prop_positive(df, dv, "nonepistemic")
    sig    <- paste0(p_to_stars(p), ifelse(p_epi < p_nepi, "", " (rev)"))

    cat(sprintf("  %-12s %-10s (epi=%.3f, nepi=%.3f, p=%.4f)\n",
                paste0(dv, ":"), sig, p_epi, p_nepi, p))

    row[[paste0(short, "_sig")]]  <- sig
    row[[paste0(short, "_epi")]]  <- p_epi
    row[[paste0(short, "_nepi")]] <- p_nepi
    row[[paste0(short, "_p")]]    <- p
  }
  results[[m]] <- as_tibble(row)
}
results <- bind_rows(results)

write_csv(results, "summary_results.csv")
cat("\nSaved to summary_results.csv\n")

cat("\n=== SUMMARY TABLE ===\n")
cat(sprintf("%-28s %12s %14s %12s\n", "Model", "Binary", "Directional", "Believes"))
cat(strrep("-", 70), "\n")
for (i in seq_len(nrow(results))) {
  cat(sprintf("%-28s %12s %14s %12s\n",
              results$model[i], results$binary_sig[i], results$dir_sig[i], results$believes_sig[i]))
}
