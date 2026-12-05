# Study-1 analysis for one LLM: descriptive tables, mixed-effects models and the
# three-panel "epistemic signature" figure.
#
#   cd r_analysis && Rscript reg.r gpt-4.1
#
# Model names: see ALL_MODELS in helpers.R. Figure is saved to pic/<model>.png.

source("helpers.R")
library(gridExtra)

args  <- commandArgs(trailingOnly = TRUE)
model <- if (length(args) > 0) args[1] else "gpt-4.1"

############################################################
# 1. DATA
############################################################
df2 <- load_decoded(model)

cat("=== domain (21 levels) ===\n"); print(table(df2$domain))
cat("=== condition ===\n");          print(table(df2$condition))
cat("=== binary ===\n");             print(table(df2$binary))
cat("=== directional ===\n");        print(table(df2$directional))
cat("=== believes ===\n");           print(table(df2$believes))
cat("=== certainty (range: -3 to 3) ===\n"); print(summary(df2$certainty))

############################################################
# 2. DESCRIPTIVES
############################################################
# For one DV: share of each answer per condition, plus mean / CI of the positive answer.
summarise_dv <- function(df, dv, positive_level) {
  proportions <- df %>%
    group_by(condition, .data[[dv]]) %>%
    summarise(Count = n(), .groups = "drop") %>%
    group_by(condition) %>%
    mutate(Total = sum(Count), Proportion = Count / Total) %>%
    ungroup()

  stats <- df %>%
    group_by(condition) %>%
    summarise(mean_score = mean(as.numeric(.data[[dv]]) - 1),
              N          = n(),
              sd         = sd(as.numeric(.data[[dv]]) - 1),
              se         = sd / sqrt(N),
              me         = qt(.975, N - 1) * sd / sqrt(N),
              .groups    = "drop")

  comprehensive <- proportions %>% left_join(stats, by = "condition")
  print(comprehensive)
  list(all = comprehensive, points = comprehensive %>% filter(.data[[dv]] == positive_level))
}

TB <- summarise_dv(df2, "believes",    "believes")
D  <- summarise_dv(df2, "directional", "directional")
BP <- summarise_dv(df2, "binary",      "binary")

############################################################
# 3. MODELS
############################################################
model_BinaryProbable     <- fit_dv(df2, "binary")
model_BinaryProbableCert <- fit_dv(df2, "binary", with_certainty = TRUE)
model_Directionality     <- fit_dv(df2, "directional")
model_DirectionalityCert <- fit_dv(df2, "directional", with_certainty = TRUE)
model_ThinkBelieve       <- fit_dv(df2, "believes")
model_ThinkBelieveCert   <- fit_dv(df2, "believes", with_certainty = TRUE)

print(table(df2$directional, df2$condition))
print(summary(model_BinaryProbable))
print(summary(model_BinaryProbableCert))
print(summary(model_Directionality))
print(summary(model_DirectionalityCert))
print(summary(model_ThinkBelieve))
print(summary(model_ThinkBelieveCert))

# Star label for the plot bracket, or NULL when not significant.
sig_label <- function(fit) {
  stars <- p_to_stars(get_condition_p(fit))
  if (stars == "n.s.") NULL else stars
}
BP.sig <- sig_label(model_BinaryProbable)
D.sig  <- sig_label(model_Directionality)
TB.sig <- sig_label(model_ThinkBelieve)

cat("Binary/Probabilistic :", BP.sig, "\n")
cat("Directionality       :", D.sig,  "\n")
cat("Think/Believe        :", TB.sig, "\n")

############################################################
# 4. FIGURE
############################################################
plot_MainDVs <- function(data1, fill, label1, label2, data2, title,
                         positive_label, negative_label, sig_label = NULL) {
  p <- ggplot(data1, aes(x = condition, y = Proportion, fill = as.factor(!!sym(fill)))) +
    geom_bar(stat = "identity", position = "stack", alpha = 0.7) +
    scale_fill_manual(
      values = setNames(c("lightblue", "navyblue"), c(positive_label, negative_label)),
      name   = "",
      labels = c(label1, label2)
    ) +
    geom_point(data = data2, aes(x = condition, y = mean_score),
               size = 8, color = "lightblue", alpha = 0.7, show.legend = FALSE) +
    geom_point(data = data2, aes(x = condition, y = mean_score),
               size = 5, color = "black", show.legend = FALSE) +
    geom_errorbar(data = data2,
                  aes(x = condition, ymin = mean_score - me, ymax = mean_score + me),
                  width = 0.06, color = "black", linewidth = 1, show.legend = FALSE) +
    labs(title = title, y = "", x = "") +
    theme_bw() +
    theme(
      panel.background = element_blank(),
      axis.text.x      = element_text(size = 13, face = "bold", color = "black"),
      axis.text.y      = element_text(size = 12),
      plot.margin      = margin(t = 10, r = 1, b = 1, l = 1, unit = "pt"),
      plot.title       = element_text(size = 13, face = "bold", hjust = 0.5, color = "black"),
      axis.ticks.x     = element_blank(),
      legend.position  = "bottom",
      legend.text      = element_text(size = 12)
    ) +
    guides(fill = guide_legend(nrow = 1)) +
    scale_x_discrete(labels = c("epistemic"    = "Epistemic\nCondition",
                                "nonepistemic" = "Non-Epistemic\nCondition"))

  # Significance bracket between the two bars.
  if (!is.null(sig_label)) {
    p <- p +
      annotate("segment", x = 1, xend = 1, y = 1.05, yend = 1.10, color = "black", linewidth = 0.6) +
      annotate("segment", x = 1, xend = 2, y = 1.10, yend = 1.10, color = "black", linewidth = 0.6) +
      annotate("segment", x = 2, xend = 2, y = 1.05, yend = 1.10, color = "black", linewidth = 0.6) +
      annotate("text", x = 1.5, y = 1.13, label = sig_label, size = 6, fontface = "bold") +
      coord_cartesian(ylim = c(0, 1.20), clip = "off")
  }
  p
}

BP.plot <- plot_MainDVs(
  data1 = BP$all, data2 = BP$points, fill = "binary",
  positive_label = "binary", negative_label = "probabilistic",
  label1 = "Probabilistic", label2 = "Binary",
  title = "Proportion of participants choosing\nbinary over probabilistic",
  sig_label = BP.sig
)
D.plot <- plot_MainDVs(
  data1 = D$all, data2 = D$points, fill = "directional",
  positive_label = "directional", negative_label = "nondirectional",
  label1 = "Non-Directional", label2 = "Directional",
  title = "Proportion of participants choosing\ndirectional over nondirectional",
  sig_label = D.sig
)
TB.plot <- plot_MainDVs(
  data1 = TB$all, data2 = TB$points, fill = "believes",
  positive_label = "believes", negative_label = "thinks",
  label1 = "'Thinks'", label2 = "'Believes'",
  title = "Proportion of participants choosing\n'believes' over 'thinks'",
  sig_label = TB.sig
)

dir.create("pic", showWarnings = FALSE)
png(file.path("pic", paste0(model, ".png")), width = 1200, height = 600, res = 100)
grid.arrange(BP.plot, D.plot, TB.plot, ncol = 3)
dev.off()
cat("Saved figure: pic/", model, ".png\n", sep = "")
