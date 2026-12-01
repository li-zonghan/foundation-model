# Figure 3: errors with the whole training set (conventional models and tabular foundation models) and zero-shot (LLMs).
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))

groups <- c("Statistical models", "Conventional ML", "Tabular foundation models", "Large language models")
group_of <- c(families, setNames(rep(groups[3], 3), tabular), setNames(rep(groups[4], 3), llms))
position <- setNames(c(14, 13, 10.5, 9.5, 8.5, 6, 5, 4, 1.5, .5, -.5), names(group_of))
headers <- data.frame(group = groups, y = c(15.1, 11.65, 7.15, 2.65))
group_colours <- setNames(c("#656565", "#49828C", "#BD3E45", "#42658A"), groups)
point_colours <- c(group_colours, TabDPT = "#B48145", TabFM = "#4E713D")

outcomes <- bind_rows(
  filter(model_errors, training_size == "full", model %in% names(group_of)),
  zero_shot) |>
  mutate(y = position[model],
         colour = ifelse(model %in% c("TabDPT", "TabFM"), model, group_of[model]))
stopifnot(nrow(outcomes) == 41 * 11)

summaries <- outcomes |>
  group_by(outcome_kind, model, y, colour, dataset) |>
  summarise(error = mean(error), .groups = "drop_last") |>
  summarise(center = mean(error), q25 = quantile(error, .25), q75 = quantile(error, .75), .groups = "drop")

panel <- function(kind, tag) {
  labels <- c(if (kind == "continuous") c("OLS", "LASSO") else c("Logistic", "L1 logistic"),
              "Random forest", "XGBoost", "LightGBM", tabular, unname(llm_names))
  limits <- if (kind == "continuous") c(10, 50) else c(20, 60)
  reference <- filter(baseline, outcome_kind == kind, training_size == "full")$error
  ggplot(filter(outcomes, outcome_kind == kind), aes(error, y, colour = colour)) +
    geom_hline(yintercept = position, colour = "#EEEEEE", linewidth = .25) +
    geom_vline(xintercept = reference, colour = "#333333", linewidth = .4, linetype = "dotted") +
    annotate("text", x = reference, y = 16.3, label = sprintf("Baseline: %.2f%%", reference), family = font,
             size = text_size(7.2), colour = "#333333") +
    geom_point(position = position_jitter(width = 0, height = .14, seed = 42), size = 1.3, alpha = .4, stroke = 0) +
    geom_segment(data = filter(summaries, outcome_kind == kind), aes(x = q25, xend = q75, yend = y),
                 linewidth = 1.25) +
    geom_point(data = filter(summaries, outcome_kind == kind), aes(x = center), shape = 21, fill = "white",
               size = 2.2, stroke = .9) +
    # Group names stand to the left of the axis, above the model names.
    geom_text(data = headers, aes(x = -Inf, y = y, label = group, colour = group), inherit.aes = FALSE,
              family = font, fontface = "bold", size = text_size(7.5), hjust = 1.03) +
    coord_cartesian(clip = "off") +
    scale_colour_manual(values = point_colours) +
    scale_y_continuous(breaks = position, labels = labels, limits = c(-1.15, 16.8), expand = expansion(mult = 0)) +
    scale_x_continuous(limits = limits, breaks = seq(limits[1], limits[2], 10), expand = expansion(mult = 0)) +
    labs(title = paste(tag, kind_title[[kind]]), x = error_name[[kind]], y = NULL,
         subtitle = paste(n_datasets[[kind]], "datasets,", if (kind == "continuous") 33 else 8,
                          "outcomes. Lower is better")) +
    theme_paper +
    theme(legend.position = "none", axis.line.y = element_blank(), axis.ticks.y = element_blank(),
          panel.grid.major.y = element_blank(), plot.title.position = "plot", plot.margin = margin(5, 8, 5, 30))
}

save_figure(panel("continuous", "a") | panel("binary", "b"), "fig3", 183, 95)
