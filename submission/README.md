# COMM 5500 final paper: code packet

Rehan Mirza. Three analyses of how Reddit talks about AI (Nov 2021 to Oct 2026), one R script each:

| Script | Analysis | Runs in | Makes |
|---|---|---|---|
| `01_issue_counts.R` | **Issue counts:** hand-built keyword categories (jobs, data centers, regulation...) matched in every AI text | about 1 min | the keyword matching on a sample, checked against the full run; the paper's issue figures F7a-F8a |
| `02_lda.R` | **LDA topic model**, the robustness check on the embedding topic model (BERTopic) | a few min (`--quick`: under 1) | an LDA fitted on a sample with the paper's settings; the paper's LDA charts from the full model |
| `03_llm_classification.R` | **LLM classification** of topics, targets, valence, emotion and arousal | about 5 min | the request (prompt in the comments), answers parsed and checked, model selection against 150 hand-coded texts, the weighted results: figures R01-R24 |

Each script runs as it is, with no API key and no setup beyond the R packages listed at its top:

1. Unzip the packet, so that `data/` sits next to the scripts.
2. In RStudio, set the working directory to this folder (Session > Set Working Directory > To Source File Location)
   and source a script. Or, in a terminal from this folder, run `Rscript 01_issue_counts.R`.
3. Outputs go to `outputs/<analysis>/`. Each script prints what it checked.

## How each script is organised

Each analysis ran on far more text than can be shared (the LLM coded 150,908 texts; the keyword counts cover every
AI text in the study's subreddits). So each script has two kinds of section:

- **The method, rerun here on a sample with text.** Keyword patterns are built and matched. The LDA is fitted. The
  LLM request is built, and the model's saved answers are parsed and checked against the codebook. Each sample was
  drawn at random from the analysis's own inputs, and each result is compared with the full run's (for example, the
  keyword flags agree with the full run's on every sampled text).
- **The paper's tables and figures, rebuilt from the full runs' outputs.** These contain no Reddit text: keyword counts
  per subreddit and month, the full LDA's topics and shares, and the LLM's codes for every text with its sampling
  stratum. So the figures here are the paper's figures.

`03_llm_classification.R` replays the batch API's saved answers by default. With an Anthropic API key,
`--live 10` sends ten texts again, to show the call working; it costs a few cents.

## Data (`data/`, in the zip; not on GitHub)

| Folder | With Reddit text (samples) | Without text (full outputs) |
|---|---|---|
| `issues/` | `texts_sample.csv`: up to 40 texts per subreddit and kind, with the full run's flag per category | `issue_monthly.csv`: counts per subreddit, month and category; `issues.csv`: the keyword patterns |
| `lda/` | `docs_sample.csv`: up to 60 documents per subreddit and period (tokens, BERTopic's topic) | `full/`: the full model's topics, top 25 words, shares, overlap with BERTopic |
| `llm/` | `replay_texts.csv` (200 texts) and `replay_responses.jsonl` (the batch API's answers to them); `hand_codes.csv` (150 texts) | `texts.csv`, `targets.csv`, `design.csv`: codes and strata of the full run; `round2/`: every candidate model's answers to the hand-coded texts; `prompt.md`, `schema.json`, `codebook.csv`, `llm_models.csv` |

Reddit's data terms do not allow redistribution, so the texts are for checking the code only. They carry no usernames. `make_submission_data.R` built this folder from the project's local data. You do not need to run it.

## The wider project

These scripts are a condensed version of the analysis scripts in the project repository
([COMM_5500_Project-Analysis](https://github.com/ramirza1/COMM_5500_Project-Analysis); private, with access given to
the reader). That repository holds:

- the full pipeline: sampling, hand-coding sheets, the batch run and the audit;
- the embedding topic model (`02_topics.py`, Python);
- the emotion benchmarks (`10_emotion_benchmarks.py`);
- the descriptive figures (`11_descriptive figures.R`);
- the decision log (`docs/project_progress.md`).

The data come from the `reddit-data-pipeline` and `reddit-ai-politicization` repositories. Each script's header
says which project script it follows. `tests/test_submission.R` in the project repository runs this packet on fake
data and checks that it gives the project scripts' results.

Outside this paper's scope: `scripts/12_spillover.R` (politicised talk about AI across subreddits) was built in
another chat for the wider project and is not part of this submission.

## AI use

The code was written with Claude (Anthropic) in chats, and the classification used Claude Haiku through Anthropic's
API. The prompts for the code are in the chat export. The classification prompt is reproduced in full in the
comments of `03_llm_classification.R`. `AI_use_log.md` is a factual log of what the AI did and what was decided,
compiled by Claude. The paper's summary statement on AI use is Rehan's own.
