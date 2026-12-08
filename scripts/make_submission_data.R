# make_submission_data.R: builds submission/data/, the data the three submission scripts run on.
#
# Run once by Rehan, on the laptop, from the repo folder (it reads the local folders in config/paths.yaml):
#   Rscript scripts/make_submission_data.R
# Options: --config <paths.yaml>, --hand-codes <hand_coding_revised.xlsx>, --lda-run <folder>, --run <full run folder>,
#          --issue-n <texts per subreddit and kind, default 40>, --lda-n <documents per subreddit x period, default 60>,
#          --replay-n <texts, default 200>, --seed <default 20261207>; for tests: --out <folder> (default submission/data),
#          --models <llm_models.csv>, --subreddits <subreddits.csv> (default config/)
# The reader of the submission does not run this: they get submission/data/ (zipped) with the scripts.
#
# What goes in, and why. Two kinds of file:
#   samples WITH Reddit text, small, so each method can be rerun as-is: keyword matching (01), LDA fitting (02), and
#     the LLM request, parsing and checking (03). Drawn at random (seeded) from the same inputs the analysis used.
#   full outputs WITHOUT Reddit text, so the paper's tables and figures are rebuilt exactly: keyword counts per
#     subreddit and month (01), the full LDA model's topics, words and shares (02), and the LLM codes of every text
#     in the full run with its sampling stratum (03). The model selection responses (03) hold the models' answers only.
#
# data/issues/  issues.csv, subreddits.csv               the keyword list and subreddit config
#               texts_sample.csv                         sample of the texts 01_issue_counts.R counted, with the full
#                                                        run's flag for each category (to check the matching here)
#               issue_monthly.csv, issue_run_info.json   the full run's counts (01_issue_counts.R)
# data/lda/     docs_sample.csv                          sample of the pooled topic-model documents (tokens), with
#                                                        BERTopic's topic for each
#               full/                                    the full LDA run (03_lda.R): topics, top 25 words, shares,
#                                                        overlap with BERTopic, run_info.json
# data/llm/     LLM_Prompt_v2.md, llm_schema_v2.json     prompt and schema with reasoning fields (round 2)
#               LLM_Prompt_no_reasoning.md,              the request the full run sent (no reasoning fields)
#               llm_schema_v2_no_reasoning.json
#               codebook.csv, llm_models.csv             the codebook; model prices
#               replay_texts.csv, replay_responses.jsonl sample of the full run's texts and the batch API's answers
#                                                        to them, as downloaded
#               hand_codes.csv                           the hand-coded texts (round 2 codes)
#               round2/<variant>/<model>/iter<k>.jsonl   every candidate model's answers to the hand-coded texts
#               texts.csv, targets.csv, design.csv       the full run: codes per text (no text), its stratum's N and
#               run_info.json                            valid answers; targets with valence; the design table
#
# Packages: install.packages(c("arrow", "dplyr", "tidyr", "readr", "yaml", "jsonlite", "openxlsx", "openssl"))

suppressPackageStartupMessages({
  library(arrow); library(dplyr); library(tidyr); library(readr); library(yaml); library(jsonlite); library(openxlsx)
})
args <- commandArgs(trailingOnly = TRUE)
opt <- function(name, default = NULL) { i <- which(args == paste0("--", name)); if (length(i)) args[i + 1] else default }
here <- local({ f <- sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))
                if (length(f)) dirname(f[1]) else if (file.exists("scripts/make_submission_data.R")) "scripts" else "." })
repo <- normalizePath(file.path(here, ".."))
for (f in c("helpers.R", "llm.R", "full_run_data.R")) source(file.path(repo, "scripts", f))
cfg <- read_yaml(opt("config", file.path(repo, "config", "paths.yaml")))
outputs_root <- if (!is.null(cfg$outputs_root)) cfg$outputs_root else file.path(repo, "outputs")
out <- opt("out", file.path(repo, "submission", "data"))
subs_file <- opt("subreddits", file.path(repo, "config", "subreddits.csv"))
seed <- as.integer(opt("seed", "20261207"))
issue_n <- as.integer(opt("issue-n", "40")); lda_n <- as.integer(opt("lda-n", "60")); replay_n <- as.integer(opt("replay-n", "200"))
for (d in c("issues", "lda/full", "llm/round2")) dir.create(file.path(out, d), recursive = TRUE, showWarnings = FALSE)
need <- function(p) { if (!file.exists(p)) stop("Not found: ", p, call. = FALSE); p }
mb <- function(p) sprintf("%.1f MB", sum(file.size(list.files(p, recursive = TRUE, full.names = TRUE))) / 1e6)

# --------------------------------------------------------------------------- 1. issue counts (01_issue_counts.R)

cat("1. Issue counts\n")
iss_latest <- file.path(cfg$work_root, "issue_counts", "latest")
iss_info <- fromJSON(need(file.path(iss_latest, "run_info.json")))
flags_dir <- need(file.path(cfg$work_root, "issue_counts", "runs", iss_info$run_id, "item_flags"))
file.copy(need(file.path(iss_latest, "issue_monthly.csv")), file.path(out, "issues", "issue_monthly.csv"), overwrite = TRUE)
file.copy(file.path(iss_latest, "run_info.json"), file.path(out, "issues", "issue_run_info.json"), overwrite = TRUE)
file.copy(file.path(iss_latest, "issues.csv"), file.path(out, "issues", "issues.csv"), overwrite = TRUE)  # the list the run used
file.copy(subs_file, file.path(out, "issues", "subreddits.csv"), overwrite = TRUE)
issue_codes <- iss_info$categories
texts_dir <- file.path(cfg$source_root, "ai_texts")
bot_path <- file.path(cfg$source_root, "bots", "latest", "bot_ids.parquet")
bot_ids <- if (file.exists(bot_path)) read_parquet(bot_path, col_select = "id")$id else character()
scope_by <- unlist(iss_info$scope_by_subreddit)
subs <- read_csv(subs_file, col_types = cols(.default = "c"), na = character()) |>
  filter(tolower(include) == "yes", subreddit %in% names(scope_by))
set.seed(seed)
pieces <- list()
for (i in seq_len(nrow(subs))) {
  key <- tolower(subs$subreddit[i]); scope <- scope_by[[subs$subreddit[i]]]
  for (kind in c("submissions", "comments")) {
    f <- file.path(texts_dir, paste0(key, "_", kind, ".parquet")); fl <- file.path(flags_dir, paste0(key, "_", kind, ".parquet"))
    if (!file.exists(f) || !file.exists(fl)) next
    idx <- read_parquet(f, col_select = c("id", "ai"))                  # the texts in scope, as 01 counted them
    if (scope == "keywords") idx <- idx[idx$ai %in% TRUE, ]
    idx <- idx[!idx$id %in% bot_ids, ]
    if (!nrow(idx)) next
    ids <- sample(idx$id, min(issue_n, nrow(idx)))
    tx <- open_dataset(f) |> filter(id %in% ids) |> select(id, month, text) |> collect()
    fg <- open_dataset(fl) |> filter(id %in% ids) |> collect()
    names(fg)[names(fg) %in% issue_codes] <- paste0("full_", names(fg)[names(fg) %in% issue_codes])
    pieces[[length(pieces) + 1]] <- tx |> left_join(select(fg, -any_of("month")), by = "id") |>
      mutate(subreddit = subs$subreddit[i], category = subs$category[i], scope = scope,
             kind = ifelse(kind == "submissions", "post", "comment"), .after = id)
  }
}
its <- bind_rows(pieces)
write_csv(its, file.path(out, "issues", "texts_sample.csv"))
cat(sprintf("   %s texts from %d subreddits; full counts: %s rows\n", format(nrow(its), big.mark = ","), n_distinct(its$subreddit),
            format(nrow(read_csv(file.path(out, "issues", "issue_monthly.csv"), show_col_types = FALSE)), big.mark = ",")))

# --------------------------------------------------------------------------- 2. LDA (03_lda.R on 02_topics.py's sample)

cat("2. LDA\n")
lda_run <- opt("lda-run", file.path(cfg$work_root, "lda", "latest", "all_k15"))
lda_info <- fromJSON(need(file.path(lda_run, "run_info.json")))
for (f in c("topics.csv", "topic_terms_top25.csv", "shares.csv", "compare_bertopic.csv", "run_info.json"))
  if (file.exists(file.path(lda_run, f))) file.copy(file.path(lda_run, f), file.path(out, "lda", "full", f), overwrite = TRUE)
docs <- read_parquet(need(lda_info$sample)) |> filter(if (lda_info$docs == "pooled") in_pooled else in_per_subreddit)
bert_path <- file.path(dirname(dirname(lda_info$sample)), "doc_topics.parquet")
if (file.exists(bert_path)) {
  bert <- read_parquet(bert_path) |> filter(if (lda_info$docs == "pooled") model == "pooled" else model != "pooled")
  bcol <- lda_info$agreement_with_bertopic$bertopic_column %||% "topic"
  docs <- left_join(docs, bert |> select(id, bertopic = all_of(bcol)), by = "id")
} else docs$bertopic <- NA_integer_
set.seed(seed)
ds <- docs |> group_by(subreddit, period) |> slice_sample(n = lda_n) |> ungroup() |>
  transmute(id, subreddit, category, kind, month, period, tokens, bertopic,
            text = ifelse(nchar(text_clean) > 400, paste0(substr(text_clean, 1, 400), "..."), text_clean))
write_csv(ds, file.path(out, "lda", "docs_sample.csv"))
cat(sprintf("   %s documents of %s (k = %d run: %s)\n", format(nrow(ds), big.mark = ","), format(nrow(docs), big.mark = ","),
            lda_info$settings$k, basename(lda_run)))

# --------------------------------------------------------------------------- 3. LLM classification (05, 06, 07)

cat("3. LLM classification\n")
run_dir <- full_run_dir(repo, outputs_root, opt("run"))
fr <- load_full_run(run_dir, repo, subs_file)
x <- fr$texts
w_check <- ifelse(x$valid %in% TRUE & x$in_frame & x$n_valid > 0, x$N / x$n_valid, NA_real_)
if (!isTRUE(all.equal(w_check, x$w))) stop("Weights recomputed from N / n_valid differ from load_full_run()'s", call. = FALSE)
texts <- x |> transmute(id, subreddit, category, broad, tier, group, kind, period, cell, month, quarter, in_frame, stratum, N, n_valid,
                        valid, relevant, topics, proposed_new_topic, emotion, emotion_targets, arousal, seeks_information,
                        anti_ai_insult, text_valence, valence_ai_technology, valence_ai_companies, n_targets)
write_csv(texts, file.path(out, "llm", "texts.csv"), na = "")
write_csv(fr$targets |> select(id, target, other_name, valence, times_listed), file.path(out, "llm", "targets.csv"), na = "")
write_csv(fr$design, file.path(out, "llm", "design.csv"), na = "")
file.copy(file.path(run_dir, "run_info.json"), file.path(out, "llm", "run_info.json"), overwrite = TRUE)

# the request: prompt, schema and codebook of the full run (no reasoning fields, as 07 sent them)
spec <- load_coding_spec(repo, sub("^.*codebook_(v[0-9]+)\\.csv$", "\\1", fr$info$codebook %||% "config/codebook_v2.csv"),
                         reasoning = isTRUE(fr$info$reasoning))
for (r in c(TRUE, FALSE)) {                                         # both variants, named as 03_llm_classification.R reads them
  sp <- load_coding_spec(repo, "v2", reasoning = r)
  file.copy(file.path(repo, sp$prompt_file), file.path(out, "llm", if (r) "LLM_Prompt_v2.md" else "LLM_Prompt_no_reasoning.md"), overwrite = TRUE)
  file.copy(file.path(repo, sp$schema_file), file.path(out, "llm", if (r) "llm_schema_v2.json" else "llm_schema_v2_no_reasoning.json"), overwrite = TRUE)
}
file.copy(file.path(repo, spec$codebook_file), file.path(out, "llm", "codebook.csv"), overwrite = TRUE)
file.copy(opt("models", file.path(repo, "config", "llm_models.csv")), file.path(out, "llm", "llm_models.csv"), overwrite = TRUE)

# replay sample: texts and the batch API's answers to them, as downloaded (responses/*.jsonl)
smp <- read_parquet(need(file.path(run_dir, "sample.parquet")))
set.seed(seed)
rid <- sample(intersect(x$id[!is.na(x$valid)], smp$id), min(replay_n, sum(!is.na(x$valid))))
write_csv(smp |> filter(id %in% rid) |> select(id, subreddit, kind, title, text), file.path(out, "llm", "replay_texts.csv"), na = "")
lines <- unlist(lapply(sort(list.files(file.path(run_dir, "responses"), "\\.jsonl$", full.names = TRUE)), function(f) {
  l <- readLines(f, warn = FALSE, encoding = "UTF-8")
  cid <- sub('^.*?"(?:custom_id|key)"\\s*:\\s*"([^"]+)".*$', "\\1", l, perl = TRUE)
  l[cid %in% rid]
}))
writeLines(lines, file.path(out, "llm", "replay_responses.jsonl"), useBytes = TRUE)
cat(sprintf("   replay: %d texts, %d answer lines\n", length(rid), length(lines)))

# hand codes and the candidate models' answers to the hand-coded texts (round 2: codebook v2, with and without reasoning)
hc_path <- opt("hand-codes", file.path(outputs_root, "hand_coding", "20261205_145926_n150_cap1000", "hand_coding_revised.xlsx"))
hc <- read.xlsx(need(hc_path), sheet = "coding", na.strings = c("", "NA"))
write_csv(hc, file.path(out, "llm", "hand_codes.csv"), na = "")
for (variant in c("reasoning", "no_reasoning")) {
  sp <- load_coding_spec(repo, "v2", reasoning = variant == "reasoning")
  src <- file.path(outputs_root, "model_selection", "raw", sp$prompt_version)
  if (!dir.exists(src)) { cat("   round 2,", variant, ": not found (", src, ")\n"); next }
  for (f in list.files(src, "\\.jsonl$", recursive = TRUE)) {
    dest <- file.path(out, "llm", "round2", variant, f)
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    l <- readLines(file.path(src, f), warn = FALSE, encoding = "UTF-8")
    ids <- sub('^.*?"id"\\s*:\\s*"([^"]+)".*$', "\\1", l, perl = TRUE)
    writeLines(l[ids %in% hc$id], dest, useBytes = TRUE)          # answers to the hand-coded texts only
  }
  cat(sprintf("   round 2, %s: %d model runs (prompt version %s)\n", variant, length(list.files(src, "\\.jsonl$", recursive = TRUE)),
              sp$prompt_version))
}
alloc <- read_csv(file.path(repo, "config", "allocation.csv"), show_col_types = FALSE)
write_json(list(full_n = sum(alloc$n_cap1000), hand_codes_file = basename(hc_path), made = format(Sys.time(), "%Y-%m-%d %H:%M"),
                seed = seed), file.path(out, "llm", "settings.json"), auto_unbox = TRUE, pretty = TRUE)
cat(sprintf("   full run: %s texts, %s targets\n", format(nrow(texts), big.mark = ","), format(nrow(fr$targets), big.mark = ",")))

cat(sprintf("\nsubmission/data: issues %s, lda %s, llm %s. Zip the submission folder (data included) for the upload;\n",
            mb(file.path(out, "issues")), mb(file.path(out, "lda")), mb(file.path(out, "llm"))),
    "Git ignores data/. Then run each script from the submission folder to check it.\n")
