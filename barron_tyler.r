library(tidymodels)
library(tidyverse)
library(FNN)
library(ggplot2)

setwd("~/Desktop/csc_3220_final_project")

#Data Cleaning:
#(Credit to Michael for the data cleaning pipeline below)
addiction_data_raw <- read.csv("Smartphone_Usage_And_Addiction_Analysis.csv", header = TRUE, na.strings = c("", " ", "NA"))
addiction_data <- addiction_data_raw |>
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

# Removing columns where addicted_label is NA, as these would mess up our model
addiction_data <- addiction_data |>
  filter(!is.na(addicted_label))

#Removing id as it isn't pertinent to our model
addiction_data$id <- NULL

# Assigning row labels
row_labels = addiction_data[,13]

#Turning all Categorical Data into numeric
numeric_data <- addiction_data
numeric_data <- numeric_data |>
  mutate(stress_level = case_match(
    stress_level,
    "Low" ~ 1,
    "Medium" ~ 2,
    "High" ~ 3
    ),
  academic_work_impact = ifelse(academic_work_impact == "Yes", 1, 0),
  gender = as.factor(gender)
  )

#One-Hot Encoding Gender Attribute
numeric_data$gender <- model.matrix(~ gender - 1, data = numeric_data)

# Scaling

#Setting up the columns we don't want scaled as they are categorical
no_scale <- c("gender","stress_level","academic_work_impact","addicted_label")
#Values we will use to center the data
center_values <- sapply(numeric_data[, !(names(numeric_data) %in% no_scale)], mean)
#Values we will use to scale the centered data
scale_values <- sapply(numeric_data[, !(names(numeric_data) %in% no_scale)], sd)

#Actually scaling our data
scaled_data <- numeric_data
scaled_data[,1:9] <- scale(scaled_data[,1:9], center_values, scale_values)

#Set Team Seed
set.seed(3220)

#Training Set Size
train_size <- floor(0.8 * nrow(scaled_data))
#Row Numbers for Training
train_ind <- sample(seq_len(nrow(scaled_data)), size = train_size)
#Training labels
train_labels <- scaled_data[train_ind, 13]
#Testing labels
test_labels <- row_labels[-train_ind]
#Training Data
train_data <- scaled_data[train_ind,1:12]
#Testing Data
test_data <- scaled_data[-train_ind,1:12]

#Taking a sample for finding our K
sample_stuff <- sample(seq_len(nrow(train_data)), size = 50000)
subset_data <- train_data[sample_stuff, ]
subset_labels <- train_labels[sample_stuff]

# 5-Fold Cross-Validation
k_nums <- c(11, 21, 35, 51, 75, 101)
folds <- sample(rep(1:5, length.out = nrow(subset_data)))

#Running a test on a smaller sample to see which k would be best for the full dataset
results <- sapply(k_nums, function(k) {
  acc <- sapply(1:5, function(f) {
    val_idx <- which(folds == f)
    preds <- FNN::knn(
      train = subset_data[-val_idx, ],
      test = subset_data[val_idx, ],
      cl = subset_labels[-val_idx],
      k = k,
      algorithm = "kd_tree"
    )
    mean(preds == subset_labels[val_idx])
  })
  mean(acc)
  
})

cv_df <- data.frame(k = k_nums, cv_accuracy = results)

# Model (The Real One)

#Because our dataset is large, applying the regular brute force method of calculating every distance is unviable
#Instead, we'll use a kd_tree approach through the FNN package
predictions <- FNN::knn(
  train = train_data,
  test = test_data,
  cl = train_labels,
  k = 101,
  algorithm = "kd_tree"
)

mean(predictions == test_labels)
table(Predicted = predictions, Actual = test_labels)

#addicted_label = Yes -> 90.99% recall, 87.29& precision, 0.89 F1
#addicted_label = No -> 67.99% recall, 75.74% precision, 0.72 F1

#Confusion Matrix
result_df <- as.data.frame(table(Predicted = predictions, Actual = test_labels)) |>
  group_by(Actual) |>
  mutate(
    Pct = Freq / sum(Freq) * 100,
    Label = sprintf("%s\n(%.1f%%)", format(Freq, big.mark = ","), Pct)
  )

ggplot(result_df, aes(x = Actual, y = Predicted, fill = Pct)) +
  geom_tile(color = "white", linewidth = 1.5) +
  geom_text(aes(label = Label), size = 5, fontface = "bold", color = "black") +
  scale_fill_gradient(low = "#e8f1fa", high = "#4a90d9", name = "Row %") +
  scale_y_discrete(limits = c(1, 0)) +
  labs(
    title = "KNN Confusion Matrix (Accuracy: 84.26%)",
    subtitle = "Percentages show recall within each real class (n = 138,274)",
    x = "Real Class",
    y = "Predicted Class"
  ) +
  theme_minimal(base_size = 13) +
  theme(panel.grid = element_blank())

#Bar Chart
metrics_df <- data.frame(
  Class = rep(c("Class 0 (Minority)", "Class 1 (Majority)"), each = 3),
  Metric = rep(c("Precision", "Recall", "F1 Score"), times = 2),
  Score = c(0.7574, 0.6799, 0.7166,
            0.8729, 0.9099, 0.8910)
)

ggplot(metrics_df, aes(x = Metric, y = Score, fill = Class)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.65) +
  geom_text(
    aes(label = sprintf("%.2f", Score)),
    position = position_dodge(width = 0.75),
    vjust = -0.5, size = 4, fontface = "bold"
  ) +
  scale_fill_manual(values = c("#e07a5f", "#3d5a80")) +
  ylim(0, 1.05) +
  labs(
    title = "KNN Classification Performance by Class",
    subtitle = "Macro F1: 0.80  |  Weighted F1: 0.84",
    x = NULL,
    y = "Score (0 to 1)"
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "top")

#5-Fold CV Curve
cv_df$is_best <- cv_df$k == 101

ggplot(cv_df, aes(x = k, y = cv_accuracy)) +
  geom_line(color = "#3d5a80", linewidth = 1.2) +
  geom_point(aes(color = is_best, size = is_best)) +
  # Direct percentage labels above each point
  geom_text(
    aes(label = sprintf("%.2f%%", cv_accuracy * 100)),
    vjust = -1.1, size = 3.8, fontface = "bold"
  ) +
  # Vertical dashed line marking the sweet spot
  geom_vline(xintercept = 75, linetype = "dashed", color = "#e07a5f", linewidth = 0.9) +
  scale_color_manual(values = c("FALSE" = "#3d5a80", "TRUE" = "#e07a5f"), guide = "none") +
  scale_size_manual(values = c("FALSE" = 3.5, "TRUE" = 5.5), guide = "none") +
  scale_x_continuous(breaks = cv_df$k) +
  scale_y_continuous(
    labels = scales::percent_format(accuracy = 0.1),
    expand = expansion(mult = c(0.1, 0.2)) # Adds breathing room for labels
  ) +
  labs(
    title = "5-Fold Cross-Validation Tuning Curve (n = 50,000 Sample)",
    subtitle = "Validation accuracy peaks at k = 75 (83.62%), k = 101 (83.61%) chosen to account for full dataset size",
    x = "Number of Neighbors (k)",
    y = "Mean 5-Fold CV Accuracy"
  ) +
  theme_minimal(base_size = 13) +
  theme(panel.grid.minor = element_blank())

#Determining Variable Importance
eval_ind <- sample(seq_len(nrow(test_data)), size = 10000)
eval_data <- test_data[eval_ind, ]
eval_labels <- test_labels[eval_ind]

matrix_data <- as.matrix(train_data)
eval_data <- as.matrix(eval_data)

#Baseline Prediction for this Sample Size
base_prediction <- FNN::knn(
  train = matrix_data, test = eval_data, cl = train_labels,
  k = 101, algorithm = "kd_tree"
)
base_accuracy <- mean(base_prediction == eval_labels)

#Measuring Accuracy Drop to determine importance
importance <- sapply(colnames(eval_data), function(col_name) {
  shuffled_data <- eval_data
  shuffled_data[, col_name] <- sample(shuffled_data[, col_name])
  
  perm_prediction <- FNN::knn(
    train = matrix_data, test = shuffled_data, cl = train_labels,
    k = 101, algorithm = "kd_tree"
  )
  perm_accuracy <- mean(perm_prediction == eval_labels)
  
  (base_accuracy - perm_accuracy) * 100
})

importance_df <- data.frame(
  Attribute = names(importance),
  Importance = importance
) |>
  arrange(Importance) |>
  mutate(Attribute = factor(Attribute, levels = Attribute))

#Graphing Importance
ggplot(importance_df, aes(x = Importance, y = Attribute)) +
  geom_vline(xintercept = 0, color = "#8d99ae", linewidth = 0.6) +
  geom_col(fill = "#3d5a80", width = 0.65) +
  geom_text(
    aes(
      x = pmax(Importance, 0),
      label = ifelse(Importance >= 0, sprintf("-%.2f%%", Importance), sprintf("+%.2f%%", abs(Importance)))
    ),
    hjust = -0.15, size = 3.8, fontface = "bold", color = "#2b2d42"
  ) +
  scale_x_continuous(expand = expansion(mult = c(0.08, 0.2))) +
  labs(
    title = "KNN Attribute Importance",
    subtitle = "Drop in test accuracy when each attribute's values are randomly shuffled",
    x = "Accuracy Drop (Percentage Points)",
    y = NULL
  ) +
  theme_minimal(base_size = 13) +
  theme(panel.grid.major.y = element_blank())





  
  
