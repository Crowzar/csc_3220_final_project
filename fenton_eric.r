library(tidyverse)
library(tidymodels)

set.seed(3220) # Shared team seed for reproducible 80/20 split

# load and prepare data
df_labeled <- read_csv("Smartphone_Usage_And_Addiction_Analysis.csv", show_col_types = FALSE) %>%
  filter(!is.na(addicted_label)) %>% # Drop 296,302 unlabeled rows
  select(-id) %>%                    # Drop ID column
  mutate(addicted_label = factor(addicted_label, levels = c("1", "0")))

# 80/20 Train/Test Split
data_split <- initial_split(df_labeled, prop = 0.80, strata = addicted_label)
train_data <- training(data_split)
test_data  <- testing(data_split)

# Preprocessing recipe
logreg_recipe <- recipe(addicted_label ~ ., data = train_data) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# Logreg workflow
logreg_spec <- logistic_reg() %>%
  set_engine("glm") %>%
  set_mode("classification")

logreg_wf <- workflow() %>%
  add_recipe(logreg_recipe) %>%
  add_model(logreg_spec)

# Tune threshold via 5-fold CV on train_data (prevents test leakage)
cv_folds <- vfold_cv(train_data, v = 5, strata = addicted_label)
cv_res   <- fit_resamples(logreg_wf, resamples = cv_folds, control = control_resamples(save_pred = TRUE))
cv_preds <- collect_predictions(cv_res)

thresholds <- seq(0.10, 0.50, by = 0.05)

threshold_results <- map_dfr(thresholds, function(thresh) {
  cv_preds %>%
    mutate(pred_custom = factor(if_else(.pred_1 >= thresh, "1", "0"), levels = c("1", "0"))) %>%
    summarise(
      threshold = thresh,
      recall    = recall_vec(addicted_label, pred_custom),
      precision = precision_vec(addicted_label, pred_custom),
      accuracy  = accuracy_vec(addicted_label, pred_custom),
      f1        = f_meas_vec(addicted_label, pred_custom)
    )
})

# Pick highest threshold hitting >= 90% CV recall
best_thresh <- threshold_results %>%
  filter(recall >= 0.90) %>%
  slice_max(threshold, n = 1) %>%
  pull(threshold)

# Fit on full train_data & evaluate on test_data
logreg_fit <- fit(logreg_wf, data = train_data)

test_preds <- augment(logreg_fit, new_data = test_data) %>%
  mutate(pred_tuned = factor(if_else(.pred_1 >= best_thresh, "1", "0"), levels = c("1", "0")))

baseline_metrics <- metric_set(accuracy, recall, precision, f_meas)
baseline_metrics(test_preds, truth = addicted_label, estimate = .pred_class) # Default 0.50
baseline_metrics(test_preds, truth = addicted_label, estimate = pred_tuned)  # Tuned cutoff
roc_auc(test_preds, truth = addicted_label, .pred_1)

# Inspect coefficients (odds ratios per 1-SD change for numeric predictors)
tidy(logreg_fit, exponentiate = TRUE)

#Plot 1: Threshold vs Metric (using CV results & single-layer annotate)
threshold_long <- threshold_results %>%
  pivot_longer(cols = c(recall, precision, f1), names_to = "metric", values_to = "score")

ggplot(threshold_long, aes(x = threshold, y = score, color = metric)) +
  annotate("rect", xmin = 0.35, xmax = 0.50, ymin = -Inf, ymax = Inf,
           fill = "lightgreen", alpha = 0.25) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 2.5) +
  geom_hline(yintercept = c(0.90, 0.95), linetype = "dashed", color = "darkgreen") +
  labs(
    title = "Baseline Logistic Regression: Classification Metrics Across Thresholds",
    subtitle = "Shaded region (0.35-0.50) achieves the 90-95% Recall",
    x = "Classification Probability Threshold",
    y = "Metric Score",
    color = "Metric"
  ) +
  theme_minimal()