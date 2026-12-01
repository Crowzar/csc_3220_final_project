#loading initial library + reading in / filtering code
library(tidyverse)
library(naivebayes)
# Using ranger instead of randomForest because ranger is a fast, multi-threaded C++
# implementation that scales to 500k+ rows without timing out or running out of memory
library(ranger)

data <- read.csv("csc_3220_final_project/Smartphone_Usage_And_Addiction_Analysis.csv", header = TRUE)
colSums(is.na(data))
summary(data)

data2 <- data |>
  mutate(
    # Numerical variables (excluding id and the competition target addicted_label):
    # target is.na() subsets directly and replace with the computed column mean
    across(
      where(is.numeric) & !c(id, addicted_label),
      function(col) {
        col[is.na(col)] <- mean(col, na.rm = TRUE)
        col
      }
    ),
    # Categorical variables: convert any blank strings to NA first, then replace NA
    # subsets with the most frequent category (mode) via table() and which.max()
    across(
      where(is.character),
      function(col) {
        col[trimws(col) == ""] <- NA
        col[is.na(col)] <- names(which.max(table(col)))
        col
      }
    )
  )

#to show all numerical outliers
boxplot(data2$daily_screen_time_hours, data2$social_media_hours, 
        data2$gaming_hours, data2$work_study_hours, data2$sleep_hours, 
        data2$notifications_per_day, data2$app_opens_per_day, 
        data2$weekend_screen_time)

nb_boxplot_dir <- if (dir.exists("csc_3220_final_project")) {
  file.path("csc_3220_final_project", "naiveBayes_figures")
} else {
  "naiveBayes_figures"
}
dir.create(nb_boxplot_dir, showWarnings = FALSE, recursive = TRUE)
png(file.path(nb_boxplot_dir, "02_all_numerical_outliers_boxplot.png"), width = 1800, height = 1200, res = 200)
boxplot(data2$daily_screen_time_hours, data2$social_media_hours,
        data2$gaming_hours, data2$work_study_hours, data2$sleep_hours,
        data2$notifications_per_day, data2$app_opens_per_day,
        data2$weekend_screen_time)
dev.off()

#to zoom in on categories with outliers
boxplot(data2$social_media_hours, 
        data2$work_study_hours,
        data2$weekend_screen_time)

png(file.path(nb_boxplot_dir, "03_zoomed_outliers_boxplot.png"), width = 1800, height = 1200, res = 200)
boxplot(data2$social_media_hours,
        data2$work_study_hours,
        data2$weekend_screen_time)
dev.off()

#running through outliers and pruning them
x <- data2$social_media_hours
Q1 <- quantile(data2$social_media_hours, 0.25)
Q3 <- quantile(data2$social_media_hours, 0.75)
IQR <- Q3 - Q1

lb <- Q1 - 1.5 * IQR
ub <- Q3 + 1.5 * IQR

data2 <- data2[(x >= lb & x <= ub),]

#outlier 2

x <- data2$work_study_hours
Q1 <- quantile(data2$work_study_hours, 0.25)
Q3 <- quantile(data2$work_study_hours, 0.75)
IQR <- Q3 - Q1

lb <- Q1 - 1.5 * IQR
ub <- Q3 + 1.5 * IQR

data2 <- data2[(x >= lb & x <= ub),]

#outlier 3

x <- data2$weekend_screen_time
Q1 <- quantile(data2$weekend_screen_time, 0.25)
Q3 <- quantile(data2$weekend_screen_time, 0.75)
IQR <- Q3 - Q1

lb <- Q1 - 1.5 * IQR
ub <- Q3 + 1.5 * IQR

data2 <- data2[(x >= lb & x <= ub),]

#stealing code from michael (sorry bro)
#splits data and sets seed
model_data <- data2 |>
  filter(!is.na(addicted_label)) |>
  mutate(addicted_label = factor(addicted_label, levels = c(1, 0)))

unlabeled_data <- data2 |>
  filter(is.na(addicted_label)) |>
  select(-addicted_label)

set.seed(3220)

#creates model and prediction then creates confusion matrix
bayesModel <- naivebayes::naive_bayes(addicted_label ~ ., data = model_data)
bayesPrediction <- predict(bayesModel, newdata = unlabeled_data)

idx <- sample(seq_len(nrow(model_data)), size = floor(0.8 * nrow(model_data)))
train <- model_data[idx, ]
test <- model_data[-idx, ]

# Fit on the 80% training split (excluding id) and evaluate on the held-out 20% test split
bayesModel <- naivebayes::naive_bayes(addicted_label ~ ., data = train |> select(-id))
test_predictions <- predict(bayesModel, newdata = test |> select(-id, -addicted_label))

bayesTable <- table(actual = test$addicted_label, predicted = test_predictions)

# Resolve figure output paths whether the script is run from the project folder or its parent
nb_fig_dir <- if (dir.exists("csc_3220_final_project")) {
  file.path("csc_3220_final_project", "naiveBayes_figures")
} else {
  "naiveBayes_figures"
}
dir.create(nb_fig_dir, showWarnings = FALSE, recursive = TRUE)

rf_fig_dir <- if (dir.exists("csc_3220_final_project")) {
  file.path("csc_3220_final_project", "randomForest_figures")
} else {
  "randomForest_figures"
}
dir.create(rf_fig_dir, showWarnings = FALSE, recursive = TRUE)

# Convert a 2x2 confusion matrix table into a ggplot heatmap with counts and cell percentages
plot_confusion_matrix <- function(cm_table, title_text) {
  cm_df <- as.data.frame(cm_table) |>
    mutate(
      pct = Freq / sum(Freq),
      label = sprintf("%s\n(%.1f%%)", scales::comma(Freq), pct * 100)
    )

  ggplot(cm_df, aes(x = actual, y = fct_rev(predicted), fill = Freq)) +
    geom_tile(color = "white", linewidth = 0.8) +
    geom_text(aes(label = label), size = 4, fontface = "bold") +
    scale_fill_gradient(low = "#EFF3FF", high = "#2171B5", labels = scales::comma) +
    labs(
      title = title_text,
      x = "Actual Class",
      y = "Predicted Class",
      fill = "Count"
    ) +
    theme_minimal(base_size = 11) +
    theme(panel.grid = element_blank())
}

nb_cm_plot <- plot_confusion_matrix(bayesTable, "Confusion Matrix - Naive Bayes (80/20 Split)")
nb_cm_plot
ggsave(
  filename = file.path(nb_fig_dir, "01_confusion_matrix.png"),
  plot = nb_cm_plot,
  width = 6.5,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

# Compute Naive Bayes evaluation metrics (positive class = "1") from the 80/20 test predictions
nb_tp <- as.numeric(sum(test$addicted_label == "1" & test_predictions == "1"))
nb_tn <- as.numeric(sum(test$addicted_label == "0" & test_predictions == "0"))
nb_fp <- as.numeric(sum(test$addicted_label == "0" & test_predictions == "1"))
nb_fn <- as.numeric(sum(test$addicted_label == "1" & test_predictions == "0"))

nb_precision <- nb_tp / (nb_tp + nb_fp)
nb_recall <- nb_tp / (nb_tp + nb_fn)

nb_metrics <- tibble(
  metric = c("Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1 Score"),
  value = c(
    (nb_tp + nb_tn) / (nb_tp + nb_tn + nb_fp + nb_fn),
    nb_precision,
    nb_recall,
    nb_tn / (nb_tn + nb_fp),
    2 * nb_precision * nb_recall / (nb_precision + nb_recall)
  )
) |>
  mutate(metric = factor(metric, levels = metric))

nb_metrics

nb_metrics_plot <- ggplot(nb_metrics, aes(x = metric, y = value)) +
  geom_col(fill = "#2C7FB8", width = 0.65) +
  geom_text(aes(label = sprintf("%.3f", value)), vjust = -0.6, size = 3.8, fontface = "bold") +
  scale_y_continuous(limits = c(0, 1.08), labels = scales::percent_format(accuracy = 1)) +
  labs(
    title = "Naive Bayes Performance Metrics (80/20 Test Set)",
    x = NULL,
    y = "Score"
  ) +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

nb_metrics_plot
ggsave(
  filename = file.path(nb_fig_dir, "04_performance_metrics.png"),
  plot = nb_metrics_plot,
  width = 8,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

# Convert character columns to factors (required by ranger) and drop id so it isn't used as a predictor
rf_train <- train |>
  select(-id) |>
  mutate(across(where(is.character), as.factor))

rf_test <- test |>
  select(-id) |>
  mutate(across(where(is.character), as.factor))

rf_unlabeled <- unlabeled_data |>
  select(-id) |>
  mutate(across(where(is.character), as.factor))

# Train a probability Random Forest; max.depth and min.node.size cap tree complexity
# to prevent overfitting and keep runtime fast on 500k+ training rows
set.seed(3220)
rf_model <- ranger::ranger(
  formula = addicted_label ~ .,
  data = rf_train,
  num.trees = 150,
  max.depth = 12,
  min.node.size = 50,
  importance = "impurity",
  probability = TRUE,
  seed = 3220
)

rf_model

# Extract P(Addicted = 1) from ranger's probability matrix and threshold at 0.5 for class labels
rf_test_probs <- predict(rf_model, data = rf_test)$predictions[, "1"]
rf_test_pred <- factor(if_else(rf_test_probs >= 0.5, "1", "0"), levels = c("1", "0"))

rf_table <- table(actual = rf_test$addicted_label, predicted = rf_test_pred)
rf_table

# Predict probabilities and classes on the unlabeled competition rows
rf_unlabeled_probs <- predict(rf_model, data = rf_unlabeled)$predictions[, "1"]
rf_unlabeled_pred <- factor(if_else(rf_unlabeled_probs >= 0.5, "1", "0"), levels = c("1", "0"))
head(tibble(id = unlabeled_data$id, .pred_class = rf_unlabeled_pred, .pred_1 = rf_unlabeled_probs))

rf_cm_plot <- plot_confusion_matrix(rf_table, "Confusion Matrix - Random Forest (80/20 Split)")
rf_cm_plot
ggsave(
  filename = file.path(rf_fig_dir, "01_confusion_matrix.png"),
  plot = rf_cm_plot,
  width = 6.5,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

# Compute exact ROC AUC via the trapezoidal rule across sorted predicted probabilities,
# then downsample the curve to 500 points so ggplot renders quickly
y_true <- as.integer(rf_test$addicted_label == "1")
ord <- order(rf_test_probs, decreasing = TRUE)
y_ord <- y_true[ord]
tpr <- c(0, cumsum(y_ord == 1L) / sum(y_ord == 1L))
fpr <- c(0, cumsum(y_ord == 0L) / sum(y_ord == 0L))
rf_auc <- sum(diff(fpr) * (head(tpr, -1) + tail(tpr, -1)) / 2)
keep_idx <- unique(round(seq(1, length(fpr), length.out = min(500, length(fpr)))))
rf_roc_df <- tibble(fpr = fpr[keep_idx], tpr = tpr[keep_idx])

# Cast confusion counts to numeric before summing to avoid integer overflow on large datasets
tp <- as.numeric(sum(rf_test$addicted_label == "1" & rf_test_pred == "1"))
tn <- as.numeric(sum(rf_test$addicted_label == "0" & rf_test_pred == "0"))
fp <- as.numeric(sum(rf_test$addicted_label == "0" & rf_test_pred == "1"))
fn <- as.numeric(sum(rf_test$addicted_label == "1" & rf_test_pred == "0"))

rf_precision <- tp / (tp + fp)
rf_recall <- tp / (tp + fn)

rf_metrics <- tibble(
  metric = c("Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1 Score", "ROC AUC"),
  value = c(
    (tp + tn) / (tp + tn + fp + fn),
    rf_precision,
    rf_recall,
    tn / (tn + fp),
    2 * rf_precision * rf_recall / (rf_precision + rf_recall),
    rf_auc
  )
) |>
  mutate(metric = factor(metric, levels = metric))

rf_metrics

rf_metrics_plot <- ggplot(rf_metrics, aes(x = metric, y = value)) +
  geom_col(fill = "#2C7FB8", width = 0.65) +
  geom_text(aes(label = sprintf("%.3f", value)), vjust = -0.6, size = 3.8, fontface = "bold") +
  scale_y_continuous(limits = c(0, 1.08), labels = scales::percent_format(accuracy = 1)) +
  labs(
    title = "Random Forest Performance Metrics (80/20 Test Set)",
    x = NULL,
    y = "Score"
  ) +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 20, hjust = 1))

rf_metrics_plot
ggsave(
  filename = file.path(rf_fig_dir, "02_performance_metrics.png"),
  plot = rf_metrics_plot,
  width = 8,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

# Pull mean decrease in Gini impurity from ranger and sort predictors from highest to lowest
rf_vip_df <- tibble(
  variable = names(rf_model$variable.importance),
  importance = as.numeric(rf_model$variable.importance)
)

rf_vip_plot <- ggplot(rf_vip_df, aes(x = reorder(variable, importance), y = importance)) +
  geom_col(fill = "#2C7FB8") +
  coord_flip() +
  scale_y_continuous(labels = scales::comma) +
  labs(
    title = "Variable Importance - Random Forest (Impurity)",
    x = NULL,
    y = "Impurity Importance"
  ) +
  theme_minimal(base_size = 11)

rf_vip_plot
ggsave(
  filename = file.path(rf_fig_dir, "03_variable_importance.png"),
  plot = rf_vip_plot,
  width = 8.5,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

rf_roc_plot <- ggplot(rf_roc_df, aes(x = fpr, y = tpr)) +
  geom_line(color = "#2C7FB8", linewidth = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  coord_equal() +
  labs(
    title = "ROC Curve - Random Forest (80/20 Test Set)",
    subtitle = sprintf("ROC AUC = %.4f", rf_auc),
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Sensitivity)"
  ) +
  theme_minimal(base_size = 11)

rf_roc_plot
ggsave(
  filename = file.path(rf_fig_dir, "04_roc_curve.png"),
  plot = rf_roc_plot,
  width = 6.5,
  height = 6,
  dpi = 300,
  bg = "white"
)

# Summarize predicted class counts and percentages on the unlabeled rows for a sanity-check bar chart
rf_unlabeled_summary <- tibble(.pred_class = rf_unlabeled_pred) |>
  count(.pred_class) |>
  mutate(
    pct = n / sum(n),
    label = sprintf("%s (%.1f%%)", scales::comma(n), pct * 100),
    class_label = if_else(.pred_class == "1", "Addicted (1)", "Not Addicted (0)")
  )

rf_dist_plot <- ggplot(rf_unlabeled_summary, aes(x = class_label, y = n, fill = class_label)) +
  geom_col(width = 0.55, show.legend = FALSE) +
  geom_text(aes(label = label), vjust = -0.5, size = 3.8, fontface = "bold") +
  scale_y_continuous(labels = scales::comma, expand = expansion(mult = c(0, 0.12))) +
  scale_fill_manual(values = c("Addicted (1)" = "#B2182B", "Not Addicted (0)" = "#2166AC")) +
  labs(
    title = "Predicted Class Distribution on Unlabeled Data (Random Forest)",
    x = "Predicted Class",
    y = "Number of Observations"
  ) +
  theme_minimal(base_size = 11)

rf_dist_plot
ggsave(
  filename = file.path(rf_fig_dir, "05_test_prediction_distribution.png"),
  plot = rf_dist_plot,
  width = 7,
  height = 5.5,
  dpi = 300,
  bg = "white"
)
