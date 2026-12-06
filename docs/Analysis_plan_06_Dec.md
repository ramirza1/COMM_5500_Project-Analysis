**THINGS TO DO BEFORE I START WRITING**

1) Review and compile the results from the topic and emotion classification
2) Migrate descriptive statistics from "ai-politiciation" folder - and retain the ones we want for this project
3) Create and run emotion classification scripts (these will run in the background) - make sure comparisons to the LLM classification models and hand-coding are included in the script 
4) Compile charts + tables for the writeup 



**Interpreting results from the topic and emotion classification**

Almost everything ran successfully last night. We ran the claude-haiku-5-5 model at the cost of $105.80. The model successfully procssed 150,880 pieces of content, with 28 failing, so I reran those, and a third run since two remaining texts failed after the third run. 

First, let's run some validation checks to make sure the data looks sensible. The summary data is at "...COMM_5500_Project Analysis\outputs\full_run\claude-haiku-5-5_v2_no_reasoning\classifications.csv" and "...COMM_5500_Project Analysis\outputs\full_run\CLAUDE~1\CLASSI~1.PAR". We have raw data by batch at "...full_run\responses\". Things that would be helpful to audit would be:

- Number of texts in the dataset (should be 150,908 upon completion, with unique text IDs)
- Number of texts by subreddit - should match sampling allocations
- % AI relevant - this provides another precision check against the initial keyword filter (compare AI relevance in non-AI subs, which should be close to 100%, with those in AI subs; also track over time; and for submissions vs comments)
- Number of texts where topic was allocated (should be everything)
- Number of topics per text
- % of texts where new topics were suggested
- Number of texts where discrete emotion was classified (vs "none" - collectively all discrete emotions + "none" should add up to 100% of texts)
- Number of targets per discrete emotion on average
- Number of texts, grouped by # of targets attached (should range from 0-3). 
- Each targets should have an attached valence 
- Number of texts where arousal was classified (should be everything)
- % of information seeking posts
- % using anti-AI insults
- % of AI-relevant texts evaluating each target
- Score distributions for valence and arousal
- Clarify missing data - invalid classifications, non-AI-relevant texts, other refusals, texts with no evaluative target, and texts with no discrete emotion

Secondly, we want to present results that reflect the richness of the data without getting lost in it. Also data broken down too much won't have enough of a reliable sample. 

Here's the levels of analysis of the posts themselves:

- Submissions vs comments 
- Period: "before ChatGPT"/"Dec 2022-2023"/2024/2025/2026 (Jan to Oct); potential to break down into more discrete time periods, though data will be distributed unevenly
- Subreddit - for 17 focal subreddits; 3 of these are used for a comparative case study: r/antiai, r/accelerate, and r/technology
- Subreddit category: "AI communities"/"Cross-partisan Q&A"/"Environment"/"General (comparator)"/"Politics: general"/"Politics: ideological"/"Politics: partisan"/"State and local"/"Tech"/"Work and creative" + "AskReddit"
- Broader subreddit categorizations: "AI communities"/"Tech"/"Politics"/"State and local"/"Environment"/"Work and creative" + "AskReddit"

Here's the schema:


{
  "ai_relevant": {"value": },
  "topics": {"labels": [], "proposed_new_topic": },
  "targets": [
    {"target": "", "other_name": , "valence": },
    {"target": "", "other_name": , "valence": }
  ],
  "emotion": {"label": "", "targets": [{"target": "", "other_name": }, {"target": "", "other_name": }]},
  "arousal": {"},
  "flags": {"seeks_information": , "anti_ai_insult": }
}

**PROPOSED ANALYSIS**

We want to answer the following overarching questions:

- What are people discussing about AI? (building on prior topic modelling approaches)
- What are expressed sentiments toward AI, and how emotionally activated is the discourse? (valence and arousal)
- What emotions are being expressed, and towards whom?

Topical Analysis

- Overall topic prevalence 
- Topic prevalence over time
- Topic x broad subreddit categories (heatmap)
- Topic x detailed subreddit categories (heatmap)
- Topic x 17 focal subreddit categories (heatmap)
- Topical evolution for three focal subreddits: r/antiai, r/accelerate, and r/technology
- Summary of newly proposed topics (by # of mentions; top 10)

Note - since LLM classifiers allow multiple topics per text, topic prevalence can exceed 100% - normalize to 100% for stacked bars and use heatmaps, grouped bars, and line charts where possible.

Valence and arousal

Note - arousal is measured at the text level, and valence at the target level. Therefore, when looking at valence in aggregate we should calculate the mean target valence within text, and then average across texts. 

- Overall arousal and valence over time 
- Arousal and valence across targets in 2026
- Valence-arousal scatterplots for broad subreddits
- Valence-arousal scatterplots for detailed subreddits
- Valence-arousal scatterplots for 17 focal subreddits
- Replicate the scatterplots for AI technology as a target
- Valence-arousal over time for three focal subreddits 
- Valence-arousal over time for three focal subreddits with AI technology as a target
- Valence-arousal over time for three focal subreddits with AI companies as a target
- Distribution of valence towards AI technology and arousal in 2026
- Distribution of valence towards AI technology over time
- Distribution of valence towards AI technology across broad subreddits 

NOTE - the target above is only on the valence dimension. Arousal is self-oriented towards the user. 
NOTE - consider simplifying dimensions and focusing more on distributions if the averages flatten things. 

Discrete emotions

- Overall distribution of discrete emotions
- Discrete emotions over time
- Discrete emotions by broad subreddit categories, 2026
- Discrete emotions by target, 2026

NOTE - express emotions as a % of AI-relevant posts

