# Figure 4: error as a function of sample size, with the zero-shot errors of the LLMs as horizontal lines.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))

models <- c("Statistical models", "Conventional ML", tabular, llms)
labels <- c(setNames(models, models)[1:5], llm_names)
shapes <- c("Statistical models" = 0, "Conventional ML" = 16, TabPFN = 18, TabDPT = 17, TabFM = 15,
            GPT = NA, Gemini = NA, DeepSeek = NA)
lines <- c("Statistical models" = "solid", "Conventional ML" = "solid", TabPFN = "solid", TabDPT = "longdash",
           TabFM = "solid", GPT = "longdash", Gemini = "dotdash", DeepSeek = "dotted")

curves <- bind_rows(family_errors, filter(model_errors, model %in% tabular)) |>
  across_datasets(model, training_size) |>
  mutate(x = size_x[training_size]) |>
  arrange(outcome_kind, model, x) |>
  group_by(outcome_kind, model) |>
  mutate(xend = lead(x), yend = lead(error)) |>
  ungroup()
references <- across_datasets(zero_shot, model)

panel <- function(kind, tag) {
  data <- filter(curves, outcome_kind == kind)
  segments <- filter(data, !is.na(xend))
  null <- filter(baseline, outcome_kind == kind)
  limits <- if (kind == "continuous") c(19.1, 25.6) else c(34.1, 51.2)
  off <- filter(data, error > limits[2])  # drawn as text
  plot <- ggplot() + size_axis +
    geom_segment(data = filter(references, outcome_kind == kind),
                 aes(x = 0, xend = 700, y = error, yend = error, colour = model, linetype = model), linewidth = .5) +
    geom_segment(data = filter(segments, xend <= 500),
                 aes(x = x, xend = xend, y = error, yend = yend, colour = model, linetype = model), linewidth = .65) +
    geom_segment(data = filter(segments, xend == 650),
                 aes(x = x, xend = xend, y = error, yend = yend, colour = model), linewidth = .65,
                 linetype = "dashed", show.legend = FALSE) +
    geom_point(data = filter(data, error <= limits[2]), aes(x, error, colour = model, shape = model),
               size = 1.5, stroke = .55) +
    geom_line(data = null, aes(x, error), colour = "#333333", linewidth = .4, linetype = "dotted") +
    annotate("text", x = 620, y = if (kind == "continuous") 24.48 else 50.62, label = "Baseline", family = font,
             size = text_size(7), colour = "#333333") +
    scale_colour_manual(values = colours, limits = models, labels = labels) +
    scale_shape_manual(values = shapes, limits = models) +
    scale_linetype_manual(values = lines, limits = models) +
    scale_y_continuous(breaks = if (kind == "continuous") 20:25 else c(35, 40, 45, 50)) +
    coord_cartesian(ylim = limits, expand = FALSE) +
    labs(title = paste(tag, kind_title[[kind]]), subtitle = paste("Mean across", n_datasets[[kind]], "datasets"),
         x = "Sample size", y = error_name[[kind]]) +
    guides(shape = "none", linetype = "none",
           colour = if (kind == "binary") "none" else guide_legend(nrow = 2, byrow = TRUE, override.aes = list(
             shape = unname(shapes[models]), linetype = unname(lines[models]), linewidth = .65))) +
    theme_paper
  if (nrow(off) > 0) {
    plot <- plot + annotate("text", x = 62, y = limits[2] - .08, hjust = 0, vjust = 1, family = font,
                            size = text_size(7), colour = colours[["Statistical models"]],
                            label = sprintf("Statistical N = %s: %.1f%%", off$training_size, off$error))
  }
  plot
}

figure <- (panel("continuous", "a") | panel("binary", "b")) + plot_layout(guides = "collect") &
  theme(legend.position = "bottom")
save_figure(figure, "fig4", 183, 92)
