# Data

- `outcomes.csv`: the 41 outcomes (`dataset, outcome, outcome_kind, scale_low, scale_high`). The scale range turns mean
  absolute errors into percentages.
- `llm_errors.csv`: errors of the LLMs by dataset, outcome, model, prompt and repeat, computed by `src/llm/score.py`,
  which describes the columns. `in_paper` = 1 marks the rows used in the paper.

## `responses/` — LLM responses, one JSON file per dataset × model × prompt

Every file has the same structure:

```json
{
  "metadata": {
    "dataset": "climate2", "model": "GPT", "model_version": "gpt-5.6-luna", "prompt": "Few-shot",
    "n_examples": 5, "variant": null, "outcomes": ["belief", "concern", "donation", "intent", "policies"],
    "n_rows": 15355
  },
  "results": [
    {"participant_id": "climate2:10000", "repeat": 1, "example_ids": ["climate2:12825", "..."],
     "responses": {"raw_answers": {"Belief_Post_2_1": 67, "Belief_Post_1_1": 62, "Belief_Post_3_1": 47}, "score": 60.67},
     "predictions": {"belief": 60.67}}
  ]
}
```

- One record is one call: a participant of the test set, answered in one of five repeats.
- `participant_id` links a response to the participant in the human data.
- `responses` holds the model's answers to the survey items. `predictions` holds the outcome values scored from them
  with the original study's scoring rule (`null` = no usable answer).
- `example_ids` (few-shot) lists the participants shown as examples, in the order shown. With 25 examples every
  participant of an outcome sees the same 25, listed once per outcome in `metadata.example_ids`.

| File | Prompt |
|---|---|
| `<Model>_Zero-shot.json` | Zero-shot. One record covers all outcomes of the dataset that were asked for a participant. |
| `<Model>_Zero-shot_single-outcome.json` | Zero-shot, one outcome per call (`advocacy`, `gratitude`, and `donated` and `climate_cause_human_majority` in `climate3`). These are the zero-shot values reported in the paper for these outcomes, so that zero-shot and few-shot prompts differ only in the examples. |
| `<Model>_Few-shot-5.json`, `-10.json`, `-25.json` | Few-shot with 5, 10 or 25 examples, one outcome per call. |
| `gratitude/writing_task/<Model>.json` | What the model wrote in the writing task that came before the questions (243 participants in the two writing conditions). Each model wrote one text per participant in each of the five repeats. One of the five, drawn at random for each model and participant, is kept. The stored answers of each repeat followed the text of that repeat, so the text kept here is behind the answers of only one repeat. |

Models: `GPT` (gpt-5.6-luna), `Gemini` (gemini-3.6-flash), `DeepSeek` (deepseek-flash).

## `models/` — conventional models and tabular foundation models

- `errors.csv.gz`: prediction error of every fit (`dataset, outcome, outcome_kind, model, training_size, replicate,
  n_train, error`). `error` is the mean absolute error as a percentage of the outcome's scale range for continuous
  outcomes and the balanced error rate (%) for binary outcomes, computed on the common test participants. An empty
  `error` means there was no usable fit (the model could not be fitted in that subsample or, for a binary outcome, no
  predicted probability was saved). `training_size` is 25 to 500 or `full` (the whole training set); each has 30
  replicates. The whole training set was fitted once, and the result is repeated for the 30 replicates. Models: `OLS / Logistic`,
  `LASSO / L1`, `RF`, `XGBoost`, `LightGBM`, `TabPFN`, `TabDPT`, `TabFM`, and the naive references `MedianBaseline`
  (continuous) and `MajorityBaseline` (binary).
- `splits.csv.gz`: the fixed 80/20 split of each outcome (`dataset, outcome, participant_id, split, common_test`).
  `split` is `training_pool` or `test`. `common_test` = 1 marks the test participants on which all models are scored;
  these are the participants in `responses/`.
- `predictions_full/<dataset>.csv.gz`: saved test-set predictions of the models fitted to the whole training set
  (`outcome, model, replicate, participant_id, prediction`). For binary outcomes `prediction` is the predicted category
  (1 if the predicted probability is at least the base rate of the training set). All eight models and 41 outcomes are
  included.
- `predictions_by_size/<dataset>_<Model>.csv.gz`: saved test-set predictions at training sizes 25 to 500 (`outcome,
  training_size, replicate, participant_id, prediction`). Datasets with binary outcomes also have `probability`, the
  predicted probability; `prediction` is then the predicted category by the same base-rate rule.

## Human data (not included)

The human data belong to the original studies and are not redistributed here. They are publicly available at the links
below. The model comparison uses the control participants of each study.

| Dataset | Dataset in the paper | Source | Original data files | Control participants | *n* |
|---|---|---|---|---|---|
| `depression` | Depression | Kaveladze et al. (2026), https://osf.io/agvh6/ | `Data for Analyses/utw_allvars_analytic_sample_(n=7505).csv`, `Data for Analyses/demogs_before_impute.Rdata` | passive control condition, baseline survey | 1,504 |
| `gratitude` | Gratitude | Coles et al. (2026), https://osf.io/ae385/ | `data/final-data/GlobalGratitude_Final_Cleaned.Rds` | US participants, three control conditions pooled | 529 |
| `vaccine1` | Vaccination intentions, Experiment 1 | Allen et al. (2024), https://osf.io/68mn9/ | `data/experiment1_data_cleaned.tsv` | control condition | 1,782 |
| `vaccine2` | Vaccination intentions, Experiment 2 | Allen et al. (2024), https://osf.io/68mn9/ | `data/experiment2_data_cleaned.tsv` | ten control conditions pooled | 894 |
| `climateLLM` | Climate intervention tournament, US sample | Vlasceanu et al. (2024), https://osf.io/ytf89/ | `ClimateManylabs_Data/cleaned_notimers/data_notimers.csv` | US participants in the control condition | 669 |
| `climate2` | Climate messages | Voelkel et al. (2026), https://osf.io/2mcf8/ | `Data/CCC - Data - Recoded.csv`, `Data/CCC - Data - Deidentified.csv` | three neutral control conditions pooled | 3,183 |
| `advocacy` | Climate advocacy | Goldwert et al. (2026), https://osf.io/wv7c3/ | `data/advocacy_data.csv` | control condition | 1,739 |
| `climate3` | Climate action | Sinclair et al. (2025), https://osf.io/x9c6j/ | `data/demographics_data.csv`, `data/other_dvs_data.csv`, `data/actions_data.csv`, `data/petitions_data.csv` | control condition | 850 |
| `persuade` | Policy persuasion | Broockman et al. (2024), https://osf.io/zfh3y/ | `BKCM_Replication.zip` | participants assigned once to the control condition with a valid response | 5,903 |
| `antidemocratic` | Antidemocratic attitudes | Voelkel et al. (2024), https://osf.io/2sv7p/ | `Data/SDC - Data - Anonymized.csv` | Democrats and Republicans in the null control condition | 5,691 |
