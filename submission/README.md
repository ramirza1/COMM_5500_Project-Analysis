# COMM 5500 final paper: code packet

This document provides detail on three analyses on Reddit discussions related to AI from November 2021 to October 2026.

It covers three R scripts:

`01_issue_counts.R`. **Issue counts analysis.** In the file `issues/csv`, I mapped keyword terms to salient issue dimensions (e.g., "layoffs" to `labor_automation`, "dead internet" to `bots_social_media`). I look up these terms in my corpus, that has been pre-filtered to contain only AI-related content, and match individual texts (posts and submissions) to the corresponding issue dimensions. The script also produces the corresponding figures for issue dimension mapping.

`02_lda.R` ***LDA topic model.** This an LDA topic model, adapting from the script in class, applied to the pre-filtered AI data corpus to examine what topics naturally arise from the data. The analysis is conducted on 17 pooled subreddits, and the script also produces the corresponding figures. My paper discussion compares findings to a BERTopic model approach and the issue counts analysis, and breakdown of posts by topic-focused flairs on r/antiai, r/accelerate, and r/technology, two specialist AI communities and one broader based technology community.  

`03_llm_classification.R`. **LLM classification of topics, targets, valence, emotion, and arousal.** The script includes the prompt for the LLMs, model selection process vs 150 hand-coded texts (captured in `hand_codes.csv` which is extracted from `hand_coding_revised.xslx`), and results from the final model run.This model took a couple of hours to run and cost ~$100, so results from the model runs are pre-loaded.

Each script runs as it is, with no API key and no setup beyond the R packages listed at its top:

1. Unzip the folder.
2. Open the project `COMM_5500_Project-Analysis.Rproj` and run the three scripts subsequently. 
3. Outputs go to `outputs/<analysis>/`. Each script prints what it checked.

These scripts are a subset of the analysis scripts in the project repository
([COMM_5500_Project-Analysis](https://github.com/ramirza1/COMM_5500_Project-Analysis)). This repository also contains the full pipeline, including sampling, hand-coding, the API call, and data audits; BERTtopic embedding topic model (`02_topics.py`, Python); emotion benchmark models (`10_emotion_benchmarks.py`); and descriptive figures (`11_descriptive figures.R`).

The data were produced from the `reddit-data-pipeline` and `reddit-ai-politicization` repositories, both of wihch are public on my GitHub. Headers in scripts describe how the data was produced. 