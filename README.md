# COMM 5500 Introduction to Computational Social Science Research: final paper analysis

Analysis code for the COMM 5500 final paper (University of Pennsylvania, December 2026), by
[Rehan Mirza](https://rehanmirza.net): topics and emotions in AI discussion across 150 Reddit communities,
November 2021 to October 2026.

**RQs:** What topics are discussed on Reddit in relation to AI, and how do they change over time and across
communities? What emotions are expressed, and towards whom? Three analyses on the same filtered dataset, with
descriptive statistics as context and the keyword analysis as a validation check (revised 4 Dec):

1. **Embedding-based topic model** (BERTopic architecture), with **LDA** (in R) as a robustness check.
2. **LLM topic classification**, TopicGPT-style, on a stratified sample (about 1,000 items per subreddit).
3. **LLM emotion classification** on the same sample: discrete emotions, their targets, valence and arousal,
   validated against hand coding.

The starting point is the **filtered AI dataset** from the
[`reddit-ai-politicization`](https://github.com/ramirza1/reddit-ai-politicization) project (read-only here),
built from Parquet made by [`reddit-data-pipeline`](https://github.com/ramirza1/reddit-data-pipeline).
Scripts from `reddit-ai-politicization` are brought over one at a time and sense-checked; whether each is
copied (with a provenance note at the top) or rewritten is decided per script.

**Progress, key decisions, existing scripts and AI use to date:** [`docs/project_progress.md`](docs/project_progress.md).

**Submission packet:** [`submission/`](submission/README.md) has the three analyses as runnable R scripts (issue counts,
LDA, LLM classification), with sample data (made by `scripts/make_submission_data.R`, not in Git) and an AI-use log.

**Appendix C:** `appendix/appendix_c.Rmd` knits every chart and table already saved in `outputs/` into one PDF (no
analysis rerun). Exhibits, order and captions are listed in `appendix/exhibits.csv`. It needs xelatex and the Aptos fonts.

**No Reddit data is stored in Git.** Data lives on the external drive and in local working folders,
set in `config/paths.yaml`.

## Layout

```
config/
  paths.example.yaml   copy to paths.yaml (not in Git) and edit for this computer
docs/                  project progress, notes on data and methods
scripts/               analysis scripts, numbered in run order
tests/                 checks on small fake data
outputs/               figures and tables (only the latest figures are tracked in Git)
```

## Setup (Windows, PowerShell)

```
cd <your projects folder>
git clone https://github.com/ramirza1/COMM_5500_Project-Analysis.git
cd COMM_5500_Project-Analysis
python -m venv $HOME\venvs\comm5500        # venv kept outside any synced folder
$HOME\venvs\comm5500\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy config\paths.example.yaml config\paths.yaml     # then edit paths.yaml
```

If the repo sits in a synced folder (OneDrive, Dropbox), keep the virtual environment outside it
(here `$HOME\venvs\comm5500`) so the sync does not copy thousands of package files.
Activate it each session with `$HOME\venvs\comm5500\Scripts\Activate.ps1`.

Topic modelling needs extra, large packages (PyTorch): install them only if that stage is used,
with `pip install torch` (CPU build) and then `pip install -r requirements-topics.txt`.

VS Code: open the repo folder, then Ctrl+Shift+P > **Python: Select Interpreter** > **Enter interpreter path**,
then `$HOME\venvs\comm5500\Scripts\python.exe`. VS Code remembers it for this folder and
activates the venv in new terminals and notebooks.

R scripts: open `COMM_5500_Project-Analysis.Rproj` in RStudio (or the repo folder in VS Code).
R packages: `install.packages(c("arrow", "dplyr", "tidyr", "readr", "yaml", "jsonlite", "quanteda", "topicmodels", "openssl", "openxlsx", "httr2", "curl", "ggplot2"))`.

## Scripts

| Script | What it makes |
|---|---|
| `scripts/01_issue_counts.R` | Keyword categories (`config/issues.csv`) in every text of the AI working set: counts per subreddit and month, a flag file per subreddit (which text matched which category, no text), and a hand-check sample. R version of `06_issue_counts.py`; same regex engine (RE2, through Arrow) and the same counts. Whole AI communities by default (`--scope keywords` for keyword matches only). `Rscript scripts/01_issue_counts.R`; test first with `--subreddits antiai Conservative` |
| `scripts/02_topics.py` | Embedding topic model (BERTopic architecture). Copy of `09_topics.py` (reddit-ai-politicization, 5 Dec 2026): same sampling, cleaning, models and outputs; reads texts from `source_root`, writes to `work_root`, reuses that repo's cached embeddings. New: saves the drawn sample (`sample/sample_texts.parquet`: cleaned, lemmatized and tokenized text with the stopword list) for the LDA, so both models use the same documents and words. `--sample-only` draws and saves the sample without modelling. Needs `requirements-topics.txt` |
| `scripts/03_lda.R` | LDA robustness check (quanteda, topicmodels): Gibbs, k = 15, alpha = 5 / k, seed 100, on the pooled sample `02_topics.py` saved, so it models the same documents and words as BERTopic (no cleaning of its own). Outputs topics, top words, examples, shares by subreddit x period and the overlap with BERTopic's topics (ARI, NMI). `Rscript scripts/03_lda.R` (`--quick` to test, `--k`, `--label all_sample` after a `--sample-only` run) |
| `scripts/04_hand_sample.R` | The hand-coding sample: 150 texts (`--n`) spread over the cells of `config/allocation.csv` in proportion to the cap-1,000 allocation (`--cap 400`), drawn from the measurement half with the topic model's rules (cleaning, 20 words, bots, duplicates). Writes `hand_coding.xlsx` with dropdowns for every coding column (`--codebook`, default v2), instructions and the codebook. `--exclude-ids` keeps a later round apart from an earlier one; `--blank-from <run folder>` writes a blank sheet for an existing sample (a second coder) without drawing. Drawing is in `scripts/sampling.R`, shared with 07 |
| `scripts/05_model_selection.R` | Model selection, adapted from the week 15 class script: each candidate model (`config/llm_models.csv`) codes the hand-coded texts N times (`--iterations`, default 3) with the codebook prompt and schema; scores per dimension against the hand codes; the cheapest model above the threshold (`--threshold`, default 0.6), with the Pareto frontier and projected cost of the full run. `--dry-run` writes each model's request without sending it; responses are saved as they arrive, so reruns resume. `--sample hand_sample.csv` runs the models while you hand-code; `--coded <file> --score-only` scores them afterwards without new calls. API keys: `docs/API_Keys.txt` (ignored by Git; placeholders in `docs/API_Keys.example.txt`). `--codebook v1\|v2` (default v1), `--no-reasoning`, `--label`. The requests are built in `scripts/llm.R`, shared with 07 |
| `scripts/06_model_selection_round_2.R` | Round 2: runs 05 with codebook v2 on the revised hand codes (`hand_coding_revised.xlsx`), once with reasoning and once without (the variant the full run sends), then a side-by-side table of scores and projected costs. `--variants`, and any 05 option (`--only`, `--iterations`, `--score-only`) |
| `scripts/07_full_classification.R` | The full run: draws the cap-1,000 allocation (158,348 texts) from the measurement half, then codes it with the model in `config/full_run.yaml` through the providers' batch APIs (`scripts/batch.R`: half price; Gemini through its native batch API), without reasoning fields. A pilot batch first; the rest only if the pilot's answers are valid. Resumable (`state.json`): `--status`, `--no-wait`, `--retry-failed`, `--dry-run`. Writes `outputs/full_run/<model>_<codebook>_no_reasoning/classifications.csv` (one row per text), `targets.csv`, `topics.csv` |
| `scripts/08_audit_full_run.R` | Checks on the full run before analysis: texts and unique ids, texts per cell against the allocation, AI relevance (keyword-matched vs whole AI communities: a precision check on the keyword filter), topics, proposed topics, emotions, targets and valence, arousal, flags, missing data by reason. Writes `outputs/audit/audit.md` (flags failed checks) with CSVs and two figures. `--expected 150908` checks the count |
| `scripts/09_results.R` | Weighted results (each text: its cell's N / valid answers; category tier for all communities and categories, focal tier for subreddits): topics (overall, by period, broad category, category, focal subreddit, case studies, composition, proposed topics), valence and arousal (by period, by target, scatterplots, case studies, distributions), discrete emotions (overall, by period, broad category, target) and topics by affect, each with 95% intervals and n. Writes `outputs/figures/R*.png`, `outputs/tables/` and `outputs/results_index.md` (short paths: Windows cuts paths past 260 characters). Weights and estimator in `scripts/full_run_data.R` |
| `scripts/10_emotion_benchmarks.py` | Convergent validity: GoEmotions (top label mapped to the 11 codes) and PERT-EmoPair (valence, arousal) on the hand-coded texts and 2,000 full-run texts, against the hand codes, the round 2 runs and the full-run LLM codes. Runs locally (`requirements-benchmarks.txt`); `--mock` for tests |
| `scripts/dev/make_no_reasoning.py` | Makes `docs/LLM_Prompt_<v>_no_reasoning.md` and `config/llm_schema_<v>_no_reasoning.json` from a codebook version: the same rules and codes without the reasoning fields. `python scripts/dev/make_no_reasoning.py v2` |

Inputs from `reddit-ai-politicization` are read from `source_root` (never written to). The topic models (02, 03) and
keyword counts (01) write to `work_root`, with copies of the tables in `outputs/`; the hand-coding samples (04), model
selection (05, 06: runs and saved responses) and the full run (07) are written to `outputs/` only (`outputs/hand_coding/`,
`outputs/model_selection/`, `outputs/full_run/`). Tests on fake data: `Rscript tests/test_issue_counts.R`, `python tests/test_topics.py`, `Rscript tests/test_lda.R`,
`Rscript tests/test_hand_sample.R`, `Rscript tests/test_model_selection.R`, `Rscript tests/test_full_classification.R`, `Rscript tests/test_audit_results.R`, `python tests/test_emotion_benchmarks.py` (mock models and fake runs: no keys or network).
`config/subreddits.csv` and `config/keywords.csv` are copies of the lists in `reddit-ai-politicization`
(categories, and the dictionary that defined the dataset, used to flag texts matching general AI terms only).

## Status

- 1 Dec 2026: repo created with infrastructure only; analysis scripts to be written.
- 1 Dec 2026: `docs/project_progress.md` records the project up to this point (data, decisions, existing
  scripts, validation, AI use). Next: bring over scripts one at a time (descriptives, analysis 1, analysis 2), then
  LDA and TopicGPT.
- 4 Dec 2026: design revised: keyword analysis becomes validation; analyses are the topic model (+ LDA), LLM topic
  classification and LLM emotion classification, with a hosted model through an API.
- 4 Dec 2026: keyword categories v3 (`config/issues.csv`) mapped to the LLM codebook topics; `01_issue_counts.R`.
- 5 Dec 2026: `02_topics.py` (BERTopic, from `09_topics.py`) with the sample saved for the LDA.
- 5 Dec 2026: `03_lda.R` (LDA on the same sample as BERTopic).
- 5 Dec 2026: codebook v1 split into `docs/LLM_Prompt_v1.md` (the prompt), `config/llm_schema_v1.json` (the output
  schema) and `config/codebook_v1.csv` (every code, for dropdowns and scoring); `04_hand_sample.R`, `05_model_selection.R`.
- 6 Dec 2026: round 1 hand coding (150 texts) done; codebook v2 drafted (`docs/LLM_Prompt_v2.md`,
  `config/llm_schema_v2.json`, `config/codebook_v2.csv`; changes in `docs/LLM_Prompt_v2_changes.md`).
- 6 Dec 2026: model selection round 1 (codebook v1, 9 models x 3 runs): four models reach 0.60; cheapest
  gemini-3.1-flash-lite (0.608). `06_model_selection_round_2.R` (codebook v2, with and without reasoning) and
  `07_full_classification.R` (the full run through the batch APIs).
