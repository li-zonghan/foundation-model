# Supplementary Figure S1: errors of the individual conventional models and their family averages by sample size.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))

model_colours <- c("Family average" = "#676767", "OLS / Logistic" = "#A0524F", "LASSO / L1" = "#2F5687",
                   RF = "#2E6B66", XGBoost = "#B07A2A", LightGBM = "#6E558F")
model_shapes <- c("Family average" = 0, "OLS / Logistic" = 17, "LASSO / L1" = 15, RF = 15, XGBoost = 3, LightGBM = 17)

curves <- bind_rows(
  model_errors |> filter(model %in% names(families)) |> mutate(family = unname(families[model])),
  family_errors |> mutate(family = model, model = "Family average")) |>
  across_datasets(family, model, training_size) |>
  mutate(x = size_x[training_size]) |>
  arrange(outcome_kind, family, model, x) |>
  group_by(outcome_kind, family, model) |>
  mutate(xend = lead(x), yend = lead(error), complete = n_datasets == .env$n_datasets[outcome_kind],
         dashed = xend == 650 | !complete | !lead(complete)) |>
  ungroup()

panel <- function(kind, group, tag) {
  data <- filter(curves, outcome_kind == kind, family == group)
  segments <- filter(data, !is.na(xend))
  limits <- if (kind == "continuous") c(19.1, 24.5) else c(34.1, 50.4)
  shown <- filter(data, error <= limits[2])
  off <- filter(data, error > limits[2])  # drawn as text
  keys <- c("Family average", setdiff(names(model_colours)[names(model_colours) %in% data$model], "Family average"))
  names_shown <- c("Family average" = "Family average", RF = "Random forest", XGBoost = "XGBoost",
                   LightGBM = "LightGBM",
                   "OLS / Logistic" = if (kind == "continuous") "OLS" else "Logistic regression",
                   "LASSO / L1" = if (kind == "continuous") "LASSO" else "L1-penalized logistic")
  shades <- replace(model_colours, "Family average", colours[[group]])
  fraction <- function(d) sprintf("%d/%d", d$n_datasets, n_datasets[[kind]])
  plot <- ggplot() + size_axis +
    geom_segment(data = segments, aes(x = x, xend = xend, y = error, yend = yend, colour = model,
                                      linewidth = model == "Family average",
                                      linetype = ifelse(dashed, "dashed", "solid"))) +
    geom_point(data = shown, aes(x, error, colour = model, shape = model), size = 1.4, stroke = .55) +
    geom_text(data = filter(shown, !complete) |> mutate(label = sprintf("%d/%d", n_datasets, .env$n_datasets[[kind]])),
              aes(x + 9, error, label = label, colour = model), family = font, size = text_size(6.5), hjust = 0,
              vjust = -.4, show.legend = FALSE) +
    scale_colour_manual(values = shades, breaks = keys, labels = names_shown[keys]) +
    scale_shape_manual(values = model_shapes, breaks = keys, labels = names_shown[keys]) +
    scale_linewidth_manual(values = c(`TRUE` = .8, `FALSE` = .5), guide = "none") +
    scale_linetype_identity() +
    scale_y_continuous(breaks = if (kind == "continuous") 20:24 else c(35, 40, 45, 50)) +
    coord_cartesian(ylim = limits, expand = FALSE) +
    labs(title = paste(tag, if (group == "Conventional ML") "Conventional machine-learning models" else group),
         subtitle = paste0(kind_title[[kind]], ", mean across ", n_datasets[[kind]], " datasets"),
         x = "Sample size", y = error_name[[kind]]) +
    guides(colour = guide_legend(nrow = 1), shape = guide_legend(nrow = 1)) +
    theme_paper + theme(legend.position = "bottom")
  if (nrow(off) > 0) {
    partial <- ifelse(off$complete, "", sprintf(" (%s datasets)", fraction(off)))
    plot <- plot + annotate("text", x = 140, y = limits[2] - .08, hjust = 0, vjust = 1, family = font,
                            size = text_size(6.8), colour = "#555555", lineheight = .95,
                            label = paste(sprintf("%s N = %s: %.1f%%%s", names_shown[off$model], off$training_size,
                                                  off$error, partial), collapse = "\n"))
  }
  plot
}

figure <- (panel("continuous", "Statistical models", "a") | panel("continuous", "Conventional ML", "b")) /
  (panel("binary", "Statistical models", "c") | panel("binary", "Conventional ML", "d"))
save_figure(figure, "figS1", 183, 160)
