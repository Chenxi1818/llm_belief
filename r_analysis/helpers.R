# Shared helpers for reg.r and extract_results.r.
# Run the scripts from the r_analysis/ folder (opening r_analysis.Rproj does this).

suppressPackageStartupMessages({
  library(tidyverse)
  library(lme4)
  library(lmerTest)
})

DECODED_DIR <- file.path("..", "outputs", "LLM_response_decoded")

ALL_MODELS <- c(
  "qwen2.5-7b-instruct",
  "qwen2.5-72b-instruct",
  "gpt-oss-20b",
  "gpt-oss-120b",
  "llama-3.1-8b-instruct",
  "llama-3.1-70b-instruct",
  "deepseek-v3.1-671b-cloud",
  "deepseek-r1-8b",
  "gpt-3.5-turbo",
  "gpt-4.1",
  "gpt-4.1-nano"
)

# Load one model's decoded answers and label every variable.
#   condition   : 0 = epistemic, 1 = nonepistemic        (independent variable)
#   binary      : 0 = probabilistic, 1 = binary          (DV1)
#   directional : 0 = nondirectional, 1 = directional    (DV2)
#   believes    : 0 = thinks, 1 = believes               (DV3)
#   certainty   : -3 .. 3                                (control)
#   domain      : 21 topic domains                       (random intercept)
load_decoded <- function(model) {
  read_csv(file.path(DECODED_DIR, paste0(model, "_decoded_reg.csv")),
           show_col_types = FALSE) %>%
    mutate(
      condition   = factor(condition,   levels = c(0, 1), labels = c("epistemic", "nonepistemic")),
      binary      = factor(binary,      levels = c(0, 1), labels = c("probabilistic", "binary")),
      directional = factor(directional, levels = c(0, 1), labels = c("nondirectional", "directional")),
      believes    = factor(believes,    levels = c(0, 1), labels = c("thinks", "believes")),
      certainty   = as.numeric(certainty),
      domain      = factor(domain, levels = 1:21)
    )
}

# Mixed-effects logistic regression: dv ~ condition (+ certainty) + (1 | domain)
fit_dv <- function(df, dv, with_certainty = FALSE) {
  rhs <- if (with_certainty) "condition + certainty + (1 | domain)" else "condition + (1 | domain)"
  glmer(
    as.formula(paste(dv, "~", rhs)),
    family  = binomial(link = "logit"),
    data    = df,
    control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
  )
}

# p-value of the condition effect (NA if it cannot be extracted).
get_condition_p <- function(fit) {
  tryCatch(
    suppressWarnings(summary(fit)$coefficients)["conditionnonepistemic", "Pr(>|z|)"],
    error = function(e) {
      message("Could not extract p-value: ", e$message)
      NA
    }
  )
}

p_to_stars <- function(p) {
  if (is.na(p))  return("n.s.")
  if (p < .001)  return("***")
  if (p < .01)   return("**")
  if (p < .05)   return("*")
  "n.s."
}

# Share of "positive" answers (the second factor level) in one condition.
prop_positive <- function(df, dv, cond) {
  mean(as.numeric(df[[dv]][df$condition == cond]) - 1, na.rm = TRUE)
}
