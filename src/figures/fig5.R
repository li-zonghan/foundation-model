# Figure 5: smallest evaluated sample size at which the average error of a conventional model family is no greater
# than the zero-shot error of an LLM, for each outcome.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))

stages <- c(sizes, "never")
stage_x <- setNames(c(1:10, 12), stages)
row_y <- c("Statistical models" = 2.2, "Conventional ML" = .8)

matches <- family_errors |>
  inner_join(select(zero_shot, dataset, outcome, llm = model, reference = error), by = c("dataset", "outcome"),
             relationship = "many-to-many") |>
  mutate(size = match(training_size, sizes)) |>
  group_by(dataset, outcome, outcome_kind, model, llm) |>
  summarise(first = if (any(error <= reference)) min(size[error <= reference]) else length(stages),
            matched_with_all = error[training_size == "full"] <= reference[1], .groups = "drop") |>
  mutate(stage = stages[first])
stopifnot(nrow(matches) == 41 * 2 * 3)

# Dots of the same stage are placed side by side, three per row.
dots <- matches |>
  arrange(outcome_kind, llm, model, stage, dataset, outcome) |>
  group_by(outcome_kind, llm, model, stage) |>
  mutate(index = row_number() - 1, columns = pmin(3, n()), rows = ceiling(n() / columns),
         x = stage_x[stage] + .27 * (index %% columns - (columns - 1) / 2),
         y = row_y[model] + .13 * (index %/% columns - (rows - 1) / 2)) |>
  ungroup()
never <- matches |>
  group_by(outcome_kind, llm, model) |>
  summarise(count = sum(stage == "never"), .groups = "drop")

panel <- function(kind, reference, tag) {
  data <- filter(dots, outcome_kind == kind, llm == reference)
  ggplot(data, aes(x, y, colour = model)) +
    annotate("rect", xmin = 11.25, xmax = 13.45, ymin = .03, ymax = 2.96, fill = "#F4F4F4", colour = NA) +
    geom_hline(yintercept = row_y, colour = "#ECECEC", linewidth = .25) +
    geom_vline(xintercept = 11.05, colour = "#B8B8B8", linewidth = .3, linetype = "dashed") +
    geom_point(data = filter(data, matched_with_all), shape = 16, size = .9) +
    geom_point(data = filter(data, !matched_with_all), shape = 21, fill = "white", size = .9, stroke = .25) +
    geom_text(data = filter(never, outcome_kind == kind, llm == reference),
              aes(x = 13.02, y = row_y[model], label = count), family = font, fontface = "bold",
              size = text_size(7)) +
    scale_colour_manual(values = colours) +
    scale_x_continuous(breaks = stage_x, limits = c(.45, 13.45), expand = expansion(mult = 0),
                       labels = c("<=25", "50", "100", "150", "200", "250", "300", "400", "500", "All", ">All")) +
    scale_y_continuous(breaks = row_y, limits = c(.03, 2.96), expand = expansion(mult = 0),
                       labels = if (reference == "GPT") c("Statistical\nmodels", "Conventional\nML") else c("", "")) +
    labs(title = paste(tag, llm_names[[reference]]), x = "Sample size", y = NULL,
         subtitle = if (kind == "continuous") "33 continuous outcomes" else "8 binary outcomes") +
    theme_paper +
    theme(legend.position = "none", axis.text.x = element_text(size = 6, angle = 45, hjust = 1), axis.line.y = element_blank(),
          axis.ticks.y = element_blank(), panel.grid.major.y = element_blank())
}

panels <- Map(panel, rep(c("continuous", "binary"), each = 3), rep(llms, 2), letters[1:6])
save_figure(wrap_plots(panels, nrow = 2), "fig5", 183, 108)
