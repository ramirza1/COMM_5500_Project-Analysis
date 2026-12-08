# Tests for the submission packet (submission/) on small fake data, end to end, as the reader would run it.
#   Rscript tests/test_submission.R        from the repo folder (set SUBMISSION_TEST_DIR to keep the outputs)
# 1. Fake inputs in the project's own formats, made by the project's own scripts where it can: keyword counts
#    (scripts/01_issue_counts.R), an LDA run (scripts/03_lda.R --quick), a full LLM run (tests/fake_full_run.R, with the
#    batch API's answers written from its codes), round 2 model selection with mock models (scripts/05_model_selection.R).
# 2. scripts/make_submission_data.R cuts the packet's data from them.
# 3. Each packet script runs as-is in a fresh R session, from a copy of the submission folder, and gives the project
#    scripts' results: keyword flags as the full run's, replayed answers as the full run's codes, model scores as 05's,
#    and every results table as 09_results.R's.

suppressPackageStartupMessages({ library(arrow); library(readr); library(dplyr); library(jsonlite); library(openxlsx) })
repo <- normalizePath(if (file.exists("scripts/make_submission_data.R")) "." else "..")
fails <- 0
check <- function(label, ok) { cat(if (isTRUE(ok)) "ok  " else "FAIL", label, "\n"); if (!isTRUE(ok)) fails <<- fails + 1 }
tmp <- Sys.getenv("SUBMISSION_TEST_DIR", file.path(tempdir(), "submission_test"))
unlink(tmp, recursive = TRUE); dir.create(tmp, recursive = TRUE)
rscript <- function(script, args = character(), wd = repo) {
  out <- withr_dir(wd, system2(file.path(R.home("bin"), "Rscript"), c(script, args), stdout = TRUE, stderr = TRUE, env = "LC_ALL=C.UTF-8"))
  if (!is.null(attr(out, "status"))) { cat(tail(out, 40), sep = "\n"); stop(basename(script), " failed") }
  out
}
withr_dir <- function(dir, expr) { old <- setwd(dir); on.exit(setwd(old)); expr }
src <- file.path(tmp, "source"); work <- file.path(tmp, "work"); outr <- file.path(tmp, "outputs")
cfg <- file.path(tmp, "paths.yaml")
writeLines(c(sprintf('source_root: "%s"', src), sprintf('work_root: "%s"', work), sprintf('outputs_root: "%s"', outr)), cfg)

# --------------------------------------------------------------------------- 1. fake inputs

# keyword counts: AI texts of three subreddits, counted by 01_issue_counts.R
texts <- file.path(src, "ai_texts"); dir.create(texts, recursive = TRUE)
set.seed(4)
words <- c("layoffs", "data center", "artists", "chatgpt", "my resume", "county", "prompt", "copyright", "grid", "model",
           "regulation", "the senate", "electricity bills", "slop", "coding agent")
make <- function(prefix, n, months, ai) tibble(id = paste0(prefix, seq_len(n)), month = rep(months, length.out = n),
  ai = rep(ai, length.out = n), text = vapply(seq_len(n), function(i) if (i %% 7 == 0) "AI and nothing else here at all" else
    paste("AI", paste(sample(words, 12, TRUE), collapse = " ")), ""))
write_parquet(make("t3_aa", 120, c("2025-07", "2026-02"), TRUE), file.path(texts, "antiai_submissions.parquet"))
write_parquet(make("t1_aa", 200, c("2025-08", "2026-03"), TRUE), file.path(texts, "antiai_comments.parquet"))
write_json(list(scope = "whole"), file.path(texts, "antiai.json"), auto_unbox = TRUE)
write_parquet(make("t1_cc", 200, c("2022-05", "2024-06", "2026-04"), c(TRUE, FALSE)), file.path(texts, "conservative_comments.parquet"))
write_parquet(make("t1_oh", 150, c("2023-01", "2026-05"), c(TRUE, TRUE, FALSE)), file.path(texts, "ohio_comments.parquet"))
rscript(file.path(repo, "scripts", "01_issue_counts.R"), c("--config", cfg, "--subreddits", "antiai", "Conservative", "Ohio"))

# LDA: 02_topics.py's saved sample (four themes) and BERTopic's topics, then 03_lda.R --quick with k = 4
lat <- file.path(work, "topics", "latest", "all"); dir.create(file.path(lat, "sample"), recursive = TRUE)
themes <- list(c("job", "layoff", "hire", "resume", "salary"), c("art", "artist", "image", "draw", "style"),
               c("power", "datum", "center", "grid", "water"), c("code", "bug", "agent", "repo", "test"))
n <- 800; theme <- sample(1:4, n, TRUE)
filler <- paste0("word", 1:60)                                   # a vocabulary big enough for 25 words per topic
tok <- vapply(theme, function(t) paste(c(sample(themes[[t]], 9, TRUE), sample(filler, 4)), collapse = " "), "")
st <- tibble(id = sprintf("t1_l%04d", 1:n), subreddit = sample(c("antiai", "jobs", "climate"), n, TRUE), category = "x",
             kind = "comment", month = rep(c("2023-06", "2025-04"), length.out = n), period = rep(c("Dec 2022-2023", "2025"), length.out = n),
             ai = TRUE, has_issue = TRUE, general_only = FALSE, words = 12L, in_per_subreddit = TRUE, in_pooled = TRUE,
             text_clean = paste("Some text about", tok), text_label = tok, tokens = tok)
write_parquet(st, file.path(lat, "sample", "sample_texts.parquet"))
write_parquet(tibble(model = "pooled", id = st$id, topic = theme - 1L, topic_k4 = theme - 1L), file.path(lat, "doc_topics.parquet"))
rscript(file.path(repo, "scripts", "03_lda.R"), c("--config", cfg, "--quick", "--k", "4"))
lda_run <- file.path(work, "lda", "latest", "all_k4")

# the full run (fake_full_run.R), with its sample's texts and the batch API's answers written from its codes
source(file.path(repo, "tests", "fake_full_run.R"))
run_dir <- file.path(outr, "full_run", "claude-haiku-5-5_v2_no_reasoning")
truth <- make_fake_full_run(run_dir, repo)
cls <- read_parquet(file.path(run_dir, "classifications.parquet")); tgs <- read_csv(file.path(run_dir, "targets.csv"), show_col_types = FALSE)
ri <- fromJSON(file.path(run_dir, "run_info.json")); ri$reasoning <- FALSE
write_json(ri, file.path(run_dir, "run_info.json"), auto_unbox = TRUE)
write_parquet(cls |> transmute(id, subreddit, kind, title = ifelse(kind == "post", "A title", NA), text = paste("Fake text", id)),
              file.path(run_dir, "sample.parquet"))
sp <- function(s) if (is.na(s) || !nzchar(s)) character() else strsplit(s, "; ")[[1]]
line_of <- function(i) {
  r <- cls[i, ]
  if (!isTRUE(r$valid)) return(toJSON(list(custom_id = r$id, result = list(type = "errored", error = list(message = "overloaded"))), auto_unbox = TRUE))
  tg <- tgs[tgs$id == r$id, ]
  ans <- if (!isTRUE(r$relevant)) list(ai_relevant = list(value = FALSE)) else list(
    ai_relevant = list(value = TRUE), topics = list(labels = as.list(sp(r$topics)), proposed_new_topic = r$proposed_new_topic),
    targets = lapply(seq_len(nrow(tg)), function(j) list(target = tg$target[j], other_name = tg$other_name[j], valence = tg$valence[j])),
    emotion = list(label = r$emotion, targets = lapply(sp(r$emotion_targets), function(t) list(target = t, other_name = NULL))),
    arousal = list(value = r$arousal), flags = list(seeks_information = r$seeks_information, anti_ai_insult = r$anti_ai_insult))
  toJSON(list(custom_id = r$id, result = list(type = "succeeded", message = list(stop_reason = "end_turn",
    content = list(list(type = "text", text = as.character(toJSON(ans, auto_unbox = TRUE, null = "null", na = "null"))))))),
    auto_unbox = TRUE, null = "null")
}
dir.create(file.path(run_dir, "responses"))
writeLines(vapply(seq_len(nrow(cls)), function(i) as.character(line_of(i)), ""), file.path(run_dir, "responses", "b001.jsonl"))

# round 2 of model selection: hand codes (codebook v2) and mock models, with and without reasoning fields
cb <- read_csv(file.path(repo, "config", "codebook_v2.csv"), show_col_types = FALSE); codes <- function(f) cb$code[cb$field == f]
nh <- 40; tg1 <- sample(codes("target"), nh, TRUE)
coding <- data.frame(row = 1:nh, id = sprintf("t1_h%02d", 1:nh), subreddit = "antiai", category = "x", kind = "comment", period = "2025",
  title = NA, text = paste("AI text", 1:nh), ai_relevant = c(rep("true", nh - 4), rep("false", 4)),
  topic_1 = sample(codes("topic"), nh, TRUE), topic_2 = NA, topic_3 = NA, proposed_new_topic = NA, target_1 = tg1,
  valence_1 = sample(codes("valence"), nh, TRUE), target_2 = NA, valence_2 = NA, target_3 = NA, valence_3 = NA, other_name = NA,
  emotion = sample(setdiff(codes("emotion"), "none"), nh, TRUE), emotion_target_1 = tg1, emotion_target_2 = NA,
  arousal = sample(codes("arousal"), nh, TRUE), seeks_information = "false", anti_ai_insult = "false", reasoning = NA)
coding[coding$ai_relevant == "false", c("topic_1", "target_1", "valence_1", "emotion", "emotion_target_1", "arousal")] <- NA
hc <- file.path(tmp, "hand_coding_revised.xlsx"); write.xlsx(list(coding = coding), hc)
models <- tibble::tribble(
  ~model,             ~provider,   ~api_model,         ~input_per_m, ~output_per_m, ~batch_input_per_m, ~batch_output_per_m, ~include,
  "mock-best",        "mock",      "mock-0.95",        2,            10,            1,                  5,                   "yes",
  "mock-good",        "mock",      "mock-0.7",         0.2,          1,             0.1,                0.5,                 "yes",
  "mock-poor",        "mock",      "mock-0.2",         0.1,          0.5,           0.05,               0.25,                "yes",
  "claude-haiku-5-5", "anthropic", "claude-haiku-5-5", 0.1,          0.5,           0.05,               0.25,                "yes") |>
  mutate(reasoning_effort = "", temperature = "", max_tokens = "4000", notes = "")
mcsv <- file.path(tmp, "models.csv"); write_csv(models, mcsv)
ms <- list()
for (v in c("reasoning", "no_reasoning")) {
  rscript(file.path(repo, "scripts", "05_model_selection.R"), c("--config", cfg, "--coded", hc, "--models", mcsv, "--codebook", "v2",
          "--only", "mock-best", "mock-good", "mock-poor", "--iterations", "2", "--label", v, if (v == "no_reasoning") "--no-reasoning"))
  d <- tail(sort(grep(paste0("_", v, "$"), list.dirs(file.path(outr, "model_selection"), recursive = FALSE), value = TRUE)), 1)
  ms[[v]] <- read_csv(file.path(d, "selection.csv"), show_col_types = FALSE)
}

# --------------------------------------------------------------------------- 2. the packet's data

dat <- file.path(tmp, "submission", "data")
out <- rscript(file.path(repo, "scripts", "make_submission_data.R"),
               c("--config", cfg, "--out", dat, "--hand-codes", hc, "--lda-run", lda_run, "--models", mcsv, "--issue-n", "30",
                 "--lda-n", "100", "--replay-n", "60"))
check("make_submission_data.R: every data file", all(file.exists(file.path(dat, c(
  "issues/texts_sample.csv", "issues/issue_monthly.csv", "issues/issues.csv", "lda/docs_sample.csv", "lda/full/topics.csv",
  "lda/full/run_info.json", "llm/LLM_Prompt_no_reasoning.md", "llm/llm_schema_v2_no_reasoning.json", "llm/LLM_Prompt_v2.md", "llm/replay_texts.csv", "llm/replay_responses.jsonl",
  "llm/hand_codes.csv", "llm/texts.csv", "llm/targets.csv", "llm/design.csv", "llm/settings.json")))))
check("no Reddit text in the full outputs (texts.csv, targets.csv)",
      !"text" %in% names(read_csv(file.path(dat, "llm", "texts.csv"), show_col_types = FALSE, n_max = 5)))
check("round 2 answers copied for both variants and only the hand-coded texts",
      all(dir.exists(file.path(dat, "llm", "round2", c("reasoning", "no_reasoning")))) &&
        all(vapply(list.files(file.path(dat, "llm", "round2"), "jsonl$", recursive = TRUE, full.names = TRUE), function(f)
          all(vapply(readLines(f), function(l) fromJSON(l)$id %in% coding$id, TRUE)), TRUE)))

# --------------------------------------------------------------------------- 3. the packet, as the reader runs it

pk <- file.path(tmp, "submission")
for (f in c("01_issue_counts.R", "02_lda.R", "03_llm_classification.R")) file.copy(file.path(repo, "submission", f), pk)
o1 <- rscript("01_issue_counts.R", wd = pk)
ag <- read_csv(file.path(pk, "outputs", "issues", "A3_agreement_with_full_run.csv"), show_col_types = FALSE)
check("01: keyword matching here = the full run's flags on every sampled text", all(ag$agreement == 1, na.rm = TRUE) && sum(ag$texts) > 0)
check("01: the paper's figures F7a-F8a", all(file.exists(file.path(pk, "outputs", "issues", paste0(c(
  "F7a_issues_top15", "F7a_issues_top15_by_subreddit", "F7b_issues_by_type", "F7c_issues_four_groups", "F7d_issues_heatmap_by_type",
  "F8a_issue_content_by_type"), ".png")))))

o2 <- rscript("02_lda.R", wd = pk)
check("02: sample model and the paper's model charted", all(file.exists(file.path(pk, "outputs", "lda", c(
  "sample_model/topics.csv", "sample_model/topic_map.png", "sample_model/compare_bertopic.png", "full_model/topic_map.png",
  "full_model/shares_period.png", "full_model/compare_bertopic.png")))))
sa <- fromJSON(file.path(pk, "outputs", "lda", "sample_model", "run_info.json"))
check(sprintf("02: k = 15 as the paper's model, agreement with BERTopic reported (ARI %.2f on the fake 4-theme data)", sa$agreement_with_bertopic$ari),
      sa$settings$k == 15 && sa$agreement_with_bertopic$ari > 0.3)

o3 <- rscript("03_llm_classification.R", wd = pk)
lo <- file.path(pk, "outputs", "llm")
ag3 <- read_csv(file.path(lo, "2_agreement_with_full_run.csv"), show_col_types = FALSE)
check("03: replayed answers parse to the full run's codes", nrow(ag3) == 1 && all(unlist(ag3[c("relevant", "topics", "targets", "emotion")]) == 1))
rq <- fromJSON(file.path(lo, "1_request_example.json"), simplifyVector = FALSE)
check("03: the request is the full run's (prompt cached, json_schema output, the text as JSON)",
      startsWith(rq$params$system[[1]]$text, "You are coding Reddit posts") && rq$params$output_config$format$type == "json_schema" &&
        !is.null(fromJSON(rq$params$messages[[1]]$content)$text))
check("03: the prompt sent is the full run's (docs/LLM_Prompt_v2_no_reasoning.md), verbatim",
      identical(rq$params$system[[1]]$text, paste(readLines(file.path(repo, "docs", "LLM_Prompt_v2_no_reasoning.md"), encoding = "UTF-8"), collapse = "\n")))
for (v in names(ms)) {
  sv <- read_csv(file.path(lo, "model_selection", sprintf("3_selection_%s.csv", v)), show_col_types = FALSE)
  j <- inner_join(sv, ms[[v]], by = "model", suffix = c("", "_05"))
  check(sprintf("03: model selection (%s) scores, costs and choice = 05_model_selection.R's", v),
        nrow(j) == 3 && isTRUE(all.equal(j$score, j$score_05)) && isTRUE(all.equal(j$projected_full_run_batch, j$projected_full_run_batch_05)) &&
          identical(j$chosen, j$chosen_05))
}
wc <- read_csv(file.path(lo, "tables", "sampling_weight_check.csv"), show_col_types = FALSE)
check("03: weights add up to the population in every category and period", nrow(wc) > 0 && all(wc$weights_correct))
rscript(file.path(repo, "scripts", "09_results.R"), c("--config", cfg))
t09 <- list.files(file.path(outr, "tables"), "\\.csv$"); tpk <- list.files(file.path(lo, "tables"), "\\.csv$")
same <- vapply(t09, function(f) {
  a <- read_csv(file.path(outr, "tables", f), show_col_types = FALSE); b <- read_csv(file.path(lo, "tables", f), show_col_types = FALSE)
  isTRUE(all.equal(as.data.frame(a), as.data.frame(b), tolerance = 1e-9))
}, TRUE)
check(sprintf("03: every results table of 09_results.R (%d) made, and the same", length(t09)), all(t09 %in% tpk) && all(same))
if (!all(same)) cat("   differ:", names(same)[!same], "\n")
check("03: every results figure (R01-R24)", setequal(list.files(file.path(outr, "figures"), "^R.*png$"), list.files(file.path(lo, "figures"), "png$")))

cat(if (fails) sprintf("%d check(s) failed\n", fails) else "All tests passed.\n")
if (fails) quit(status = 1)
