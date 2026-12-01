# Data and style shared by the figures. Everything is computed from the files in data/:
#   data/models/errors.csv.gz   errors of the conventional models and tabular foundation models, per fit
#   data/llm_errors.csv         errors of the LLMs, per repeat
# Errors are averaged over replicates (or repeats) within each outcome, then over the outcomes of a dataset, and then
# over datasets.
suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
})

script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
repository <- normalizePath(file.path(dirname(script), "..", ".."))
font <- "Helvetica"

sizes <- c("25", "50", "100", "150", "200", "250", "300", "400", "500", "full")
size_x <- setNames(c(25, 50, 100, 150, 200, 250, 300, 400, 500, 650), sizes)  # x position; 650 is the whole training set
families <- c("OLS / Logistic" = "Statistical models", "LASSO / L1" = "Statistical models",
              RF = "Conventional ML", XGBoost = "Conventional ML", LightGBM = "Conventional ML")
tabular <- c("TabPFN", "TabDPT", "TabFM")
llms <- c("GPT", "Gemini", "DeepSeek")
llm_names <- c(GPT = "GPT-5.6-Luna", Gemini = "Gemini-3.6-Flash", DeepSeek = "DeepSeek-V4-Flash")
colours <- c("Statistical models" = "#676767", "Conventional ML" = "#49828C", TabPFN = "#BD3E45", TabDPT = "#B48145",
             TabFM = "#4E713D", GPT = "#2F5687", Gemini = "#AD711D", DeepSeek = "#785195")

kind_title <- c(continuous = "Continuous outcomes", binary = "Binary outcomes")
error_name <- c(continuous = "MAE (% of scale range)", binary = "Balanced error rate (%)")
n_datasets <- c(continuous = 9, binary = 3)

# ---- Conventional models and tabular foundation models ----
fits <- read.csv(file.path(repository, "data/models/errors.csv.gz"), colClasses = c(training_size = "character"))

# Mean error over replicates, per outcome, model and sample size. Gratitude has 423 participants in its whole training
# set, which stand in for a sample of 500.
model_errors <- fits |>
  filter(!is.na(error)) |>
  group_by(dataset, outcome, outcome_kind, model, training_size) |>
  summarise(error = mean(error), .groups = "drop")
model_errors <- bind_rows(
  model_errors,
  model_errors |> filter(dataset == "gratitude", training_size == "full") |> mutate(training_size = "500"))

# Family averages: mean over the models of a family that could be fitted.
family_errors <- model_errors |>
  filter(model %in% names(families)) |>
  mutate(model = unname(families[model])) |>
  group_by(dataset, outcome, outcome_kind, model, training_size) |>
  summarise(error = mean(error), .groups = "drop")

# ---- LLMs ----
llm_runs <- read.csv(file.path(repository, "data/llm_errors.csv")) |> filter(in_paper == 1)
llm_errors <- llm_runs |>
  group_by(dataset, outcome, outcome_kind, model, n_examples) |>
  summarise(error = mean(error), .groups = "drop")
zero_shot <- filter(llm_errors, n_examples == 0)

# Mean over the outcomes of each dataset, then over datasets.
across_datasets <- function(data, ...) {
  data |>
    group_by(outcome_kind, ..., dataset) |>
    summarise(error = mean(error), .groups = "drop_last") |>
    summarise(error = mean(error), n_datasets = n(), .groups = "drop")
}

baseline <- model_errors |>
  filter(model %in% c("MedianBaseline", "MajorityBaseline")) |>
  across_datasets(training_size) |>
  mutate(x = size_x[training_size]) |>
  arrange(x)

# ---- Style ----
theme_paper <- theme_classic(base_family = font, base_size = 8) + theme(
  axis.text = element_text(size = 7, colour = "#333333"),
  axis.title = element_text(size = 8),
  axis.line = element_line(linewidth = .3, colour = "#888888"),
  axis.ticks = element_line(linewidth = .3, colour = "#888888"),
  panel.grid.major.y = element_line(linewidth = .2, colour = "#ECECEC"),
  plot.title = element_text(face = "bold", size = 8.5, hjust = 0, margin = margin(b = 4)),
  plot.subtitle = element_text(size = 7.5, colour = "#555555", margin = margin(b = 4)),
  plot.margin = margin(4, 3, 3, 3),
  legend.title = element_blank(),
  legend.text = element_text(size = 7),
  legend.key.width = grid::unit(5, "mm"),
  legend.key.height = grid::unit(3, "mm"))

text_size <- function(points) points / ggplot2::.pt

# Sample-size axis: the whole training set is drawn apart from the numeric sizes.
size_axis <- list(
  annotate("rect", xmin = 585, xmax = 700, ymin = -Inf, ymax = Inf, fill = "#F7F7F7", colour = NA),
  geom_vline(xintercept = 550, colour = "#BDBDBD", linewidth = .25, linetype = "dotted"),
  scale_x_continuous(breaks = c(0, 100, 200, 300, 400, 500, 650),
                     labels = c("0", "100", "200", "300", "400", "500", "All"),
                     limits = c(0, 700), expand = expansion(mult = 0)))

save_figure <- function(figure, name, width, height) {
  path <- file.path(repository, "outputs/figures", paste0(name, ".pdf"))
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  ggsave(path, figure, width = width, height = height, units = "mm", device = grDevices::pdf, useDingbats = FALSE)
  message("wrote ", path)
}
