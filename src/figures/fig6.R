# Figure 6: error of the LLMs with 0, 5, 10 or 25 examples in the prompt, and of the other models given the same 25
# participants (the sample of 25 in replicate 1).
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))

models <- c(llms, "Statistical models", "Conventional ML", tabular)
labels <- c(llm_names, setNames(models, models)[4:8])
shapes <- c(GPT = 16, Gemini = 16, DeepSeek = 16, "Statistical models" = 0, "Conventional ML" = 16,
            TabPFN = 18, TabDPT = 17, TabFM = 15)
lines <- c(GPT = "longdash", Gemini = "dotdash", DeepSeek = "dotted", "Statistical models" = "blank",
           "Conventional ML" = "blank", TabPFN = "blank", TabDPT = "blank", TabFM = "blank")
others_x <- c("Statistical models" = 27.2, "Conventional ML" = 28.4, TabPFN = 29.6, TabDPT = 30.8, TabFM = 32)

few_shot <- across_datasets(llm_errors, model, n_examples)
same_25 <- fits |>
  filter(training_size == "25", replicate == 1, !is.na(error)) |>
  mutate(model = ifelse(model %in% names(families), families[model], model)) |>
  group_by(dataset, outcome, outcome_kind, model) |>
  summarise(error = mean(error), .groups = "drop") |>
  across_datasets(model)
others <- same_25 |> filter(model %in% names(others_x)) |> mutate(x = others_x[model])
null_25 <- filter(same_25, model %in% c("MedianBaseline", "MajorityBaseline"))

panel <- function(kind, tag) {
  limits <- if (kind == "continuous") c(20.4, 25.4) else c(37.5, 50.6)
  height <- diff(limits)
  reference <- filter(null_25, outcome_kind == kind)$error
  data <- filter(few_shot, outcome_kind == kind)
  off <- filter(others, outcome_kind == kind, error > limits[2])  # drawn as text
  plot <- ggplot() +
    geom_hline(yintercept = reference, linetype = "dotted", linewidth = .45) +
    annotate("text", x = 0, y = reference, label = "Baseline (n = 25)", family = font, size = text_size(7),
             hjust = 0, vjust = -.5) +
    annotate("segment", x = 26.6, xend = 32.8, y = limits[1] + .06 * height, yend = limits[1] + .06 * height,
             linewidth = .3, colour = "#888888") +
    annotate("text", x = 32.8, y = limits[1] + .06 * height, label = "Given the same 25", family = font,
             size = text_size(6.5), vjust = 1.4, hjust = 1, colour = "#555555") +
    geom_line(data = data, aes(n_examples, error, colour = model, linetype = model), linewidth = .6) +
    geom_point(data = data, aes(n_examples, error, colour = model, shape = model), size = 1.4) +
    geom_point(data = filter(others, outcome_kind == kind, error <= limits[2]),
               aes(x, error, colour = model, shape = model), size = 1.8, stroke = .6) +
    scale_colour_manual(values = colours, limits = models, labels = labels) +
    scale_shape_manual(values = shapes, limits = models, labels = labels) +
    scale_linetype_manual(values = lines, limits = models, labels = labels) +
    scale_x_continuous(breaks = c(0, 5, 10, 25), limits = c(-.5, 33), expand = c(0, 0)) +
    coord_cartesian(ylim = limits) +
    labs(title = paste(tag, kind_title[[kind]]), subtitle = paste("Mean across", n_datasets[[kind]], "datasets"),
         x = "Number of examples in the prompt", y = error_name[[kind]]) +
    theme_paper
  if (nrow(off) > 0) {
    plot <- plot + annotate("text", x = 33, y = limits[1] + .76 * height, hjust = 1, vjust = 0, family = font,
                            size = text_size(7), colour = colours[["Statistical models"]],
                            label = sprintf("Statistical: %.1f%%", off$error))
  }
  # One legend, taken from panel b, where every model is inside the plotted range.
  legend <- if (kind == "binary") guide_legend(nrow = 2, byrow = TRUE) else "none"
  plot + guides(colour = legend, shape = legend, linetype = legend)
}

figure <- (panel("continuous", "a") | panel("binary", "b")) + plot_layout(guides = "collect") &
  theme(legend.position = "bottom")
save_figure(figure, "fig6", 183, 96)
