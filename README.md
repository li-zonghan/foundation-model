# Foundation models for predicting human responses

Code, model outputs and figures for *Foundation models for predicting human responses: When are they useful, and how
do they compare with conventional models?* (Zonghan Li and Feng Ji).

The human data belong to the original studies and are not included. `data/README.md` lists where to download them and
describes every file in `data/`.

```
data/       LLM responses, predictions and errors of all models, train/test splits (participant IDs only)
src/llm/      prompts, API calls and scoring of the LLMs
src/models/   statistical models, conventional machine learning and tabular foundation models
src/figures/  scripts for producing the figures
src/results.py  the numbers reported in the text
outputs/    figures and the numbers reported in the text
```

## Figures

With R and the packages
`ggplot2`, `dplyr` and `patchwork`:

```bash
sh src/figures/run_all.sh
```

| Paper | Code | Output |
|---|---|---|
| Figure 3 | `src/figures/fig3.R` | `outputs/figures/fig3.pdf` |
| Figure 4 | `src/figures/fig4.R` | `outputs/figures/fig4.pdf` |
| Figure 5 | `src/figures/fig5.R` | `outputs/figures/fig5.pdf` |
| Figure 6 | `src/figures/fig6.R` | `outputs/figures/fig6.pdf` |
| Supplementary Figure S1 | `src/figures/figS1.R` | `outputs/figures/figS1.pdf` |

## Numbers in the text

With Python and the packages `numpy` and `pandas`:

```bash
python src/results.py
```

This prints the numbers in the order of the paper and writes them to `outputs/results.csv`. Two numbers need the human
data and are printed by `python -m models.score` (see below): the number of participants and the error of the mean as a
naive reference.

## Setup for the other code

```bash
pip install -r requirements.txt
cd src
```

Download the original study files listed in `data/README.md` and put them under `data/original/<dataset>/` with the
paths they have in the source repository, for example `data/original/advocacy/data/advocacy_data.csv`. Another folder
can be named with the environment variable `FOUNDATION_ORIGINAL_DATA`.

## LLMs

```bash
python -m llm.run --dataset climate2 --model gpt --examples 0          # builds the prompts, sends nothing
python -m llm.run --dataset climate2 --model gpt --examples 5 --send   # sends the requests (paid)
python -m llm.score                                                    # scores the stored responses
```

`prompt.py` holds the system prompt and the message layout, `providers.py` the request settings of the three
providers, and `datasets/` one module per dataset (profile, materials, questions and scoring rules), with the question
wording in `datasets/templates/`. API keys are read from `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` and, for Vertex AI,
Google application credentials and `GOOGLE_CLOUD_PROJECT`.

## Other models

```bash
python -m models.run --dataset climate2 --models "LASSO / L1" RF --sizes 25 full --replicates 1
```

`tables.py` builds the predictors and outcomes from the original study files, `fit.py` contains the models, and
`run.py` the train/test splits, the samples and the errors. Errors and participant-level predictions are saved to
`outputs/models/` after every fit. TabPFN runs on the device in `TABPFN_DEVICE` (`mps` in the
paper). In this article, the code for TabDPT and TabFM need a CUDA GPU and the downloaded model files (`TABDPT_CHECKPOINT`, `TABFM_CHECKPOINT`).

```bash
python -m models.score   # errors from the saved predictions, about a minute
```

`score.py` computes the errors from the saved predictions and the original study files, and compares them with
`data/models/errors.csv.gz`.