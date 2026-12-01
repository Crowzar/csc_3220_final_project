library(tidyverse)

# Resolve CSV and figure paths whether run from the project folder or its parent
data_path <- if (file.exists("Smartphone_Usage_And_Addiction_Analysis.csv")) {
  "Smartphone_Usage_And_Addiction_Analysis.csv"
} else {
  file.path("csc_3220_final_project", "Smartphone_Usage_And_Addiction_Analysis.csv")
}

fig_dir <- if (dir.exists("csc_3220_final_project")) {
  file.path("csc_3220_final_project", "eda_figures")
} else {
  "eda_figures"
}
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

# Read raw dataset with readr::read_csv() for speed (~988k rows)
raw_data <- read_csv(
  data_path,
  na = c("", " ", "NA"),
  show_col_types = FALSE
)

# 1. Missing values per column (raw data)
missing_df <- raw_data |>
  summarise(across(everything(), ~ mean(is.na(.)))) |>
  pivot_longer(everything(), names_to = "column", values_to = "pct_missing") |>
  filter(pct_missing > 0)

missing_plot <- ggplot(missing_df, aes(x = reorder(column, pct_missing), y = pct_missing)) +
  geom_col(fill = "#2C7FB8") +
  geom_text(
    aes(label = sprintf("%.1f%%", pct_missing * 100)),
    hjust = -0.15,
    size = 3.5,
    fontface = "bold"
  ) +
  coord_flip() +
  scale_y_continuous(
    labels = scales::percent_format(accuracy = 1),
    expand = expansion(mult = c(0, 0.15))
  ) +
  labs(
    title = "Missing Values by Column (Raw Dataset)",
    subtitle = "addicted_label is ~30% NA because those rows form the unlabeled test set",
    x = NULL,
    y = "Percent Missing"
  ) +
  theme_minimal(base_size = 11)

ggsave(
  filename = file.path(fig_dir, "01_missing_values.png"),
  plot = missing_plot,
  width = 8.5,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

# Clean data using the team's mean (numeric) and mode (categorical) imputation
clean_data <- raw_data |>
  mutate(
    across(
      where(is.numeric) & !c(id, addicted_label),
      function(col) {
        col[is.na(col)] <- mean(col, na.rm = TRUE)
        col
      }
    ),
    across(
      where(is.character),
      function(col) {
        col[trimws(col) == ""] <- NA
        col[is.na(col)] <- names(which.max(table(col)))
        col
      }
    )
  )

labeled_data <- clean_data |>
  filter(!is.na(addicted_label)) |>
  mutate(
    addicted_status = factor(
      addicted_label,
      levels = c(1, 0),
      labels = c("Addicted (1)", "Not Addicted (0)")
    )
  )

# 2. Target class balance (labeled rows)
class_df <- labeled_data |>
  count(addicted_status) |>
  mutate(
    pct = n / sum(n),
    label = sprintf("%s (%.1f%%)", scales::comma(n), pct * 100)
  )

class_plot <- ggplot(class_df, aes(x = addicted_status, y = n, fill = addicted_status)) +
  geom_col(width = 0.55, show.legend = FALSE) +
  geom_text(aes(label = label), vjust = -0.5, size = 3.8, fontface = "bold") +
  scale_y_continuous(
    labels = scales::comma,
    expand = expansion(mult = c(0, 0.12))
  ) +
  scale_fill_manual(
    values = c("Addicted (1)" = "#B2182B", "Not Addicted (0)" = "#2166AC")
  ) +
  labs(
    title = "Target Class Distribution (Labeled Data)",
    subtitle = "Dataset is moderately imbalanced (~71% Addicted vs. ~29% Not Addicted)",
    x = NULL,
    y = "Number of Observations"
  ) +
  theme_minimal(base_size = 11)

ggsave(
  filename = file.path(fig_dir, "02_target_class_balance.png"),
  plot = class_plot,
  width = 7,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

# 3. Faceted density plots of numeric predictors split by addiction status
# Sample 50,000 rows so density curves are smooth and render quickly
set.seed(3220)
num_long <- labeled_data |>
  slice_sample(n = min(50000, nrow(labeled_data))) |>
  select(addicted_status, where(is.numeric), -id, -addicted_label) |>
  pivot_longer(-addicted_status, names_to = "feature", values_to = "value")

dist_plot <- ggplot(num_long, aes(x = value, fill = addicted_status, color = addicted_status)) +
  geom_density(alpha = 0.35, linewidth = 0.7) +
  facet_wrap(~ feature, scales = "free", ncol = 3) +
  scale_fill_manual(values = c("Addicted (1)" = "#B2182B", "Not Addicted (0)" = "#2166AC")) +
  scale_color_manual(values = c("Addicted (1)" = "#B2182B", "Not Addicted (0)" = "#2166AC")) +
  labs(
    title = "Numeric Feature Distributions by Addiction Status",
    subtitle = "50,000-row random sample from labeled data",
    x = NULL,
    y = "Density",
    fill = "Status",
    color = "Status"
  ) +
  theme_minimal(base_size = 10) +
  theme(legend.position = "top")

ggsave(
  filename = file.path(fig_dir, "03_numeric_distributions_by_class.png"),
  plot = dist_plot,
  width = 11,
  height = 8,
  dpi = 300,
  bg = "white"
)

# 4. Addiction rate across categorical predictors
cat_long <- labeled_data |>
  select(addicted_label, gender, stress_level, academic_work_impact) |>
  pivot_longer(-addicted_label, names_to = "feature", values_to = "category") |>
  group_by(feature, category) |>
  summarise(
    addiction_rate = mean(addicted_label == 1),
    n = n(),
    .groups = "drop"
  )

cat_plot <- ggplot(cat_long, aes(x = category, y = addiction_rate)) +
  geom_col(fill = "#2C7FB8", width = 0.6) +
  geom_text(
    aes(label = sprintf("%.1f%%", addiction_rate * 100)),
    vjust = -0.5,
    size = 3.5,
    fontface = "bold"
  ) +
  facet_wrap(~ feature, scales = "free_x") +
  scale_y_continuous(
    limits = c(0, 1.05),
    labels = scales::percent_format(accuracy = 1)
  ) +
  labs(
    title = "Smartphone Addiction Rate by Categorical Feature",
    x = NULL,
    y = "Addiction Rate (%)"
  ) +
  theme_minimal(base_size = 11)

ggsave(
  filename = file.path(fig_dir, "04_categorical_addiction_rates.png"),
  plot = cat_plot,
  width = 10,
  height = 5,
  dpi = 300,
  bg = "white"
)

# 5. Correlation matrix heatmap of numeric features + addicted_label
corr_mat <- clean_data |>
  select(where(is.numeric), -id) |>
  cor(use = "pairwise.complete.obs")

corr_df <- as.data.frame(as.table(corr_mat)) |>
  rename(var1 = Var1, var2 = Var2, corr = Freq)

corr_plot <- ggplot(corr_df, aes(x = var1, y = fct_rev(var2), fill = corr)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%.2f", corr)), size = 3) +
  scale_fill_gradient2(
    low = "#2166AC",
    mid = "white",
    high = "#B2182B",
    midpoint = 0,
    limits = c(-1, 1),
    name = "Correlation"
  ) +
  coord_fixed() +
  labs(
    title = "Correlation Matrix of Numeric Variables (Including Addicted Label)",
    x = NULL,
    y = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid = element_blank()
  )

ggsave(
  filename = file.path(fig_dir, "05_correlation_matrix.png"),
  plot = corr_plot,
  width = 9.5,
  height = 8,
  dpi = 300,
  bg = "white"
)
