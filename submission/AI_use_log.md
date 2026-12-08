# AI-use log: COMM 5500 final paper (Rehan Mirza)

**Compiled by Claude (Anthropic) on 7 December 2026**, at Rehan's request, from the project's Git history, its
decision log (`docs/project_progress.md`) and the chat it accompanies. It is a factual record for disclosure. It
is not part of the paper's text: the paper's summary statement on AI use is written by Rehan. The full prompts and
outputs are in the chat exports submitted with this packet.

## 1. AI tools used, and for what

| Tool | Used for | Where it shows |
|---|---|---|
| **Claude, chat assistant** (claude.ai and Claude Code; mainly the chat this log accompanies, plus the earlier chats listed in `docs/project_progress.md` section 8) | Writing and revising code; drafting project documentation (progress doc, READMEs, this log); debugging from console output and figures Rehan pasted | Chat exports; commits authored "Claude" and pull requests #1-26 in the project repo |
| **claude-haiku-5-5 through Anthropic's batch API** | Classification: each of 150,908 sampled texts coded for topics, targets and valence, emotion, arousal and two flags, with the codebook prompt | `03_llm_classification.R`, which loads the prompt from `data/llm/` (its header names the files); `data/llm/` |
| **Candidate models for model selection** (OpenAI gpt-6-luna, gpt-5.6-luna, gpt-5.4-mini, gpt-6.1-terra, gpt-6.1-sol; Anthropic claude-haiku-5-5, claude-sonnet-5-5; Google gemini-3.1-flash-lite, gemini-3.5-flash-lite) | Each coded the 150 hand-coded texts three times, to choose the classifier | `03_llm_classification.R` section 3; `data/llm/round2/` |
| **GoEmotions and PERT-EmoPair** (pretrained models, run locally) | External benchmarks for the emotion, valence and arousal codes (project repo, `10_emotion_benchmarks.py`; not in this packet) | Project repo |

No AI generated text for the paper itself.

**Data given to the chat assistant.** It never had the Reddit data. It worked from the code, console output, error
messages, aggregate tables and figures that Rehan pasted. Once, the hand-coding workbook (150 texts with Rehan's
codes) was attached, to debug a crash in the scoring script. Every analysis ran on Rehan's laptop.

Texts were sent to the classification models through their APIs, as the course allows ("units of text to an AI for
classification"). This followed a decision on 4 Dec: texts carry no usernames, and the providers' paid API terms
exclude training on inputs.

## 2. Division of labour

**Rehan:**
- Designed the study: the research questions, the three analyses, the subreddits, the window and the sampling plan.
- Made the analytic decisions in the log below.
- Ran every script on the real data and checked the outputs.
- Hand-coded the 150-text gold standard, then recoded it for codebook v2, and wrote the round 1 codebook revisions.
- Chose the classifier.
- Interpreted the audit: kept duplicate targets as their mean, and judged the proposed topics and "other" targets.
- Asked for specific figure changes, and corrected the communities' start dates.
- Migrated the descriptive figures, and writes the paper.

**Claude:**
- Wrote the analysis code from Rehan's specifications: scripts 01-10, the shared helpers, the tests on fake data,
  and this packet.
- Helped draft the codebook prompt (v1, 4 Dec), and converted it to v2 from Rehan's revisions.
- Proposed methods for Rehan to accept or reject: the combined sampling design, the Pareto rule for model selection,
  and batch processing.
- Found and fixed bugs, mostly from the console output Rehan shared.
- Wrote project documentation.

**Checks on AI-written code:**
- Every script has tests on fake data with known answers.
- Rehan ran each script on the real data and compared the results with expectations.
- This packet is tested against the project scripts: `tests/test_submission.R`, which checks the same flags, scores
  and tables.

## 3. Key decisions (from 1 December)

| Date | Decision | Made by |
|---|---|---|
| 1 Dec | New repository for the paper; LDA in R as the robustness check | Rehan |
| 4 Dec | Keyword analysis becomes validation; emotion classification added; a hosted LLM rather than a local one; a stratified sample of about 1,000 texts per subreddit; hand coding as the gold standard | Rehan (advisor feedback) |
| 4 Dec | Codebook v1 and keyword categories v3 mapped to its topics | Rehan, with Claude drafting |
| 5 Dec | Topic models on the discovery half of the data, LLM coding on the measurement half (discover then measure) | Rehan |
| 5 Dec | Model selection: the cheapest model whose agreement with the hand codes reaches a threshold (0.6), with the dearest models as a ceiling | Rehan (rule from the week 15 class script); Claude implemented |
| 6 Dec | Codebook v2 from round 1 hand coding (25 topics, 14 targets) | Rehan's revisions; Claude converted |
| 6 Dec | Round 2: models judged without reasoning fields, as the full run sends them; **claude-haiku-5-5 chosen** (score 0.62; about $111 for the full run) | Rehan |
| 6 Dec | Full run through the batch API, cap of 1,000 texts per cell (158,348 drawn) | Rehan |
| 6 Dec | Combined sampling design for the weights | Claude proposed; Rehan accepted |
| 6 Dec | A target listed twice in a text: its valences averaged | Rehan |
| 6 Dec | Series starts: r/antiai from March 2025, r/accelerate from January 2025 | Rehan (correcting the config) |
| 6 Dec | Figures revised (colours, axes, captions, interval notes, LLM source notes) | Rehan's comments; Claude implemented |
| 7 Dec | This packet: three scripts, sample data with full outputs, replay of saved LLM answers | Rehan's plan; Claude built |
| 8 Dec | Appendix C (`appendix/appendix_c.Rmd`): every chart and table of the project, read from the saved outputs into one PDF, in Word's Aptos styles | Rehan's specification (`docs/Appendix_C_script_instructions.md`); Claude wrote the R Markdown file and the list of exhibits, including a one-sentence caption for each. Rehan added a Word version (`appendix/appendix_c_word.Rmd`); Claude rewrote the table code of both versions on 8 Dec |

Limitations noted along the way are collected in `docs/project_progress.md`, section 5. For example: agreement with
the hand codes is an upper bound (the codebook was revised on those texts), and there is only one hand coder.

## 4. Where the prompts are

- **Prompts used to write code:** in the chat exports submitted with the paper. The specification for Appendix C is
  also saved as `docs/Appendix_C_script_instructions.md`. Its exhibit captions were drafted by Claude in
  `appendix/exhibits.csv`, the file the appendix reads them from.
- **Prompts sent through an API:**
  - the classification prompts are not repeated in the script's comments (about 400 lines each). `03_llm_classification.R`
    reads them from `data/llm/` (`LLM_Prompt_v2.md` with reasoning fields, `LLM_Prompt_no_reasoning.md` without, the
    version the full run sent), and its header lists them;
  - the round 2 prompts (with and without reasoning fields) are `docs/LLM_Prompt_v2.md` and
    `docs/LLM_Prompt_v2_no_reasoning.md` in the project repo;
  - round 1 used `docs/LLM_Prompt_v1.md`.
- **Outside this paper:** `scripts/12_spillover.R` in the project repo (pull requests #27-30) was built in another
  chat for the wider project.
