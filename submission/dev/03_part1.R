# 03_llm_classification.R: topics, emotions, valence and arousal in Reddit's AI talk, coded by an LLM.
# COMM 5500 final paper, Rehan Mirza. Analysis 3 of 3 (1: issue counts; 2: LDA topic model).
#
# Run from this folder (submission/), in RStudio (open the folder, source the file) or in a terminal:
#   Rscript 03_llm_classification.R              # replays the saved answers: no API key, no cost (about 5 minutes)
#   Rscript 03_llm_classification.R --live 10    # also sends 10 sample texts to the model again (needs an Anthropic
#                                                # API key in the ANTHROPIC_API_KEY environment variable; a few cents)
# Packages: install.packages(c("dplyr", "tidyr", "readr", "ggplot2", "scales", "jsonlite")); "httr2" for --live;
#           "ggrepel" (optional) keeps scatterplot labels apart
# Reads data/llm/ (made by make_submission_data.R); writes outputs/llm/: tables (.csv), figures (.png), and
# results_index.md listing each with what it shows.
#
# What the analysis does. Each text (a post or comment about AI, in a stratified sample of 158,348 drawn across the
# subreddits and periods: see section 4) is sent to an LLM with a codebook prompt; it answers in a fixed JSON schema:
#   ai_relevant  is the text about AI?                topics    1-3 of 25 codebook topics (or a proposed new topic)
#   targets      who or what is evaluated (14 codes), each with a valence from -1 (very negative) to 1 (very positive)
#   emotion      the dominant discrete emotion (10 codes or none) and its targets
#   arousal      0 (calm) to 100 (highly activated)   flags     seeks information; anti-AI insult
# The model, claude-haiku-5-5 without reasoning fields, was chosen against 150 hand-coded texts (section 3). The full
# run went through Anthropic's batch API (half price, scripts/07_full_classification.R in the project repo).
#
# Sections:
#   1. The request: the prompt (reproduced below, verbatim), the output schema and the API call
#   2. The answers: parsed and checked against the codebook, for a sample of the full run's texts (data/llm/
#      replay_texts.csv), from the batch API's saved answers (replay) or, with --live, sent again
#   3. Validation and model selection: every candidate model's answers to the 150 hand-coded texts (3 runs each, with
#      and without reasoning fields) scored against the hand codes; quality against projected cost
#   4. The full run: sampling weights and the design-based estimator
#   5. Results: weighted shares, valence and arousal, emotions (the paper's figures R01-R24; same code as
#      scripts/09_results.R in the project repo)
#
# Provenance: sections 1-2 follow scripts/llm.R and 07_full_classification.R, section 3 follows
# 05_model_selection.R (adapted from the week 15 class script on choosing a model by quality and cost), section 4
# follows full_run_data.R, section 5 is 09_results.R. AI use: code written with Claude (Anthropic) in chats; see
# AI_use_log.md. Prompt and codebook: docs/LLM_Prompt_v2_no_reasoning.md and config/codebook_v2.csv in the project
# repo; what changed after round 1 of hand coding is in docs/Post_round_1_codebook_revisions.md.

suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(readr); library(ggplot2); library(scales); library(jsonlite) })
here <- local({
  f <- sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))
  if (length(f)) dirname(normalizePath(f[1])) else if (file.exists("03_llm_classification.R")) getwd() else
    stop("Set the working directory to the submission folder (Session > Set Working Directory)")
})
data_dir <- file.path(here, "data", "llm")
if (!dir.exists(data_dir)) stop("Not found: ", data_dir, " (unzip the data folder next to this script)")
out <- file.path(here, "outputs", "llm")
for (d in c("tables", "figures", "model_selection")) dir.create(file.path(out, d), recursive = TRUE, showWarnings = FALSE)
args <- commandArgs(trailingOnly = TRUE)
live_n <- if ("--live" %in% args) as.integer(args[which(args == "--live") + 1]) else 0L
MIN_N <- 30                                       # heatmap cells with fewer texts are left grey
`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a
t0 <- Sys.time()

# ============================================================================ 1. the request

info <- fromJSON(file.path(data_dir, "run_info.json"))          # the full run: model, codebook, counts, cost
codebook <- read_csv(file.path(data_dir, "codebook.csv"), show_col_types = FALSE)
models <- read_csv(file.path(data_dir, "llm_models.csv"), col_types = cols(.default = "c"), na = character()) |>
  mutate(across(c(input_per_m, output_per_m, batch_input_per_m, batch_output_per_m), as.numeric))
m <- models[models$model == (info$model %||% "claude-haiku-5-5"), ]
codes <- function(f) codebook$code[codebook$field == f]

# THE PROMPT, sent as the system message with every text (data/llm/prompt.md; reproduced verbatim between the lines):
# ------------------------------------------------------------------------------------------------- prompt begins
#@PROMPT@
# ------------------------------------------------------------------------------------------------- prompt ends
prompt <- paste(readLines(file.path(data_dir, "prompt.md"), warn = FALSE, encoding = "UTF-8"), collapse = "\n")

# The output schema (data/llm/schema.json): structured output, so every answer is JSON with these fields and codes.
# Numeric bounds are removed before sending (not every provider accepts them) and checked in section 2 instead.
strip_bounds <- function(x) {
  if (!is.list(x)) return(x)
  nm <- if (is.null(names(x))) rep("", length(x)) else names(x)
  lapply(x[!nm %in% c("minimum", "maximum")], strip_bounds)
}
schema_full <- fromJSON(file.path(data_dir, "schema.json"), simplifyVector = FALSE)
schema_json <- structure(as.character(toJSON(strip_bounds(schema_full$schema), auto_unbox = TRUE, null = "null")), class = "json")

# The user message: the text as JSON, as the prompt's examples show it
user_message <- function(it) as.character(toJSON(list(subreddit = it$subreddit, kind = it$kind,
                                                      title = if (is.na(it$title)) NULL else it$title, text = it$text),
                                                 auto_unbox = TRUE, null = "null"))
# The request body (Anthropic Messages API): the prompt cached (the same for every text), the schema as structured
# output. In the batch API each line is {"custom_id": <text id>, "params": <this body>}.
build_body <- function(it) list(
  model = m$api_model, max_tokens = as.integer(m$max_tokens),
  system = list(list(type = "text", text = prompt, cache_control = list(type = "ephemeral"))),
  messages = list(list(role = "user", content = user_message(it))),
  output_config = list(format = list(type = "json_schema", schema = schema_json)))

replay_texts <- read_csv(file.path(data_dir, "replay_texts.csv"), col_types = cols(.default = "c"))
example <- list(custom_id = replay_texts$id[1], params = build_body(replay_texts[1, ]))
writeLines(as.character(toJSON(example, auto_unbox = TRUE, null = "null", json_verbatim = TRUE, pretty = TRUE)),
           file.path(out, "1_request_example.json"), useBytes = TRUE)
cat(sprintf("1. Request: %s, prompt %s characters, schema %d fields; example written (no key in it)\n",
            m$api_model, comma(nchar(prompt)), length(schema_full$schema$properties)))

# ============================================================================ 2. the answers

# The batch API's results, one JSON line per text: {"custom_id", "result": {"type": "succeeded", "message": {...}}}
read_batch_line <- function(l) {
  x <- fromJSON(l, simplifyVector = FALSE)
  r <- list(id = x$custom_id, ok = FALSE, content = NA_character_, error = NA_character_, stop = NA_character_)
  if (!identical(x$result$type, "succeeded"))
    return(modifyList(r, list(error = x$result$error$error$message %||% x$result$error$message %||% x$result$type)))
  msg <- x$result$message
  modifyList(r, list(ok = TRUE, stop = msg$stop_reason %||% NA_character_,
                     content = paste(vapply(Filter(function(p) identical(p$type, "text"), msg$content), function(p) p$text, ""), collapse = "")))
}
answers <- bind_rows(lapply(readLines(file.path(data_dir, "replay_responses.jsonl"), warn = FALSE, encoding = "UTF-8"),
                            function(l) as_tibble(read_batch_line(l)))) |> mutate(source = "batch API (saved)", order = row_number())

# --live n: the same request sent again, now, through the standard Messages API
if (live_n > 0) {
  if (!requireNamespace("httr2", quietly = TRUE)) stop("--live needs httr2: install.packages(\"httr2\")")
  key <- Sys.getenv("ANTHROPIC_API_KEY")
  if (!nzchar(key)) stop("--live needs an Anthropic API key in the ANTHROPIC_API_KEY environment variable")
  send <- head(replay_texts, live_n)
  cat(sprintf("   sending %d texts to %s ...\n", nrow(send), m$api_model))
  live <- bind_rows(lapply(seq_len(nrow(send)), function(i) {
    resp <- httr2::request("https://api.anthropic.com/v1/messages") |>
      httr2::req_headers(`x-api-key` = key, `anthropic-version` = "2023-06-01") |>
      httr2::req_body_json(build_body(send[i, ]), auto_unbox = TRUE, null = "null", json_verbatim = TRUE) |>
      httr2::req_retry(max_tries = 4) |> httr2::req_error(is_error = function(r) FALSE) |> httr2::req_perform()
    b <- httr2::resp_body_json(resp)
    if (httr2::resp_status(resp) >= 400) return(tibble(id = send$id[i], ok = FALSE, error = b$error$message %||% "HTTP error"))
    tibble(id = send$id[i], ok = TRUE, stop = b$stop_reason %||% NA_character_,
           content = paste(vapply(Filter(function(p) identical(p$type, "text"), b$content), function(p) p$text, ""), collapse = ""))
  }))
  answers <- bind_rows(answers, live |> mutate(source = "live", order = row_number() + nrow(answers)))
}

# Parse and check an answer against the codebook. Unknown codes or a broken rule are listed as problems; an answer
# that is JSON with every field present is valid (as in the full run)
parse_answer <- function(content) {
  out <- list(valid = FALSE, problems = NA_character_, relevant = NA, topics = character(), proposed_new_topic = NA_character_,
              targets = tibble(target = character(), other_name = character(), valence = numeric()),
              emotion = NA_character_, emotion_targets = character(), arousal = NA_real_, seeks_information = NA, anti_ai_insult = NA)
  x <- tryCatch(fromJSON(content, simplifyVector = FALSE), error = function(e) NULL)
  if (is.null(x) || !is.list(x)) { out$problems <- "not JSON"; return(out) }
  rel <- x$ai_relevant$value
  if (!is.logical(rel) || length(rel) != 1) { out$problems <- "no ai_relevant"; return(out) }
  out$relevant <- rel
  if (!rel) { out$valid <- TRUE; return(out) }
  tp <- unique(as.character(unlist(x$topics$labels %||% list())))
  tg <- bind_rows(lapply(x$targets %||% list(), function(t) tibble(target = t$target %||% NA_character_,
                                                                   other_name = t$other_name %||% NA_character_,
                                                                   valence = as.numeric(t$valence %||% NA))))
  if (!nrow(tg)) tg <- out$targets
  et <- unique(vapply(x$emotion$targets %||% list(), function(t) t$target %||% NA_character_, ""))
  em <- x$emotion$label %||% NA_character_
  aro <- as.numeric(x$arousal$value %||% NA)
  probs <- c(if (is.null(x$topics) || is.null(x$emotion) || is.null(x$arousal) || is.null(x$flags)) "missing field",
             if (any(!tp %in% codes("topic"))) "unknown topic", if (any(!tg$target %in% codes("target"))) "unknown target",
             if (!is.na(em) && !em %in% codes("emotion")) "unknown emotion",
             if (any(!et %in% tg$target)) "emotion target not among targets",
             if (identical(em, "none") && length(et)) "emotion none with a target",
             if (any(!is.na(tg$valence) & (tg$valence < -1 | tg$valence > 1))) "valence out of range",
             if (!is.na(aro) && (aro < 0 || aro > 100)) "arousal out of range")
  new <- list(valid = !"missing field" %in% probs, problems = if (length(probs)) paste(probs, collapse = "; ") else NA_character_,
              topics = tp, proposed_new_topic = x$topics$proposed_new_topic %||% NA_character_, targets = tg,
              emotion = em, emotion_targets = et, arousal = aro,
              seeks_information = isTRUE(x$flags$seeks_information), anti_ai_insult = isTRUE(x$flags$anti_ai_insult))
  out[names(new)] <- new
  out
}
parsed <- lapply(seq_len(nrow(answers)), function(i) if (isTRUE(answers$ok[i])) parse_answer(answers$content[i]) else
  modifyList(parse_answer("x"), list(problems = paste("failed:", answers$error[i]))))
answers$valid <- vapply(parsed, function(p) p$valid, TRUE)
flat <- function(v) vapply(v, function(s) paste(sort(unique(s)), collapse = "; "), "")
coded <- answers |> transmute(source, id, order, valid, ok,
  problems = vapply(parsed, function(p) p$problems, ""), relevant = vapply(parsed, function(p) p$relevant, NA),
  topics = flat(lapply(parsed, `[[`, "topics")), targets = flat(lapply(parsed, function(p) p$targets$target)),
  emotion = vapply(parsed, function(p) p$emotion, ""), arousal = vapply(parsed, function(p) p$arousal, 0))
# a text answered twice (a retried batch): its valid answer, else the latest, as the full run kept
coded <- coded |> arrange(source, id, desc(valid), desc(order)) |> group_by(source, id) |> slice(1) |> ungroup()
write_csv(coded, file.path(out, "2_answers_sample.csv"), na = "")

# The same codes as the full run's for these texts? (replay: yes, by construction; live: run-to-run consistency)
full_codes <- read_csv(file.path(data_dir, "texts.csv"), col_types = cols(.default = "c")) |>
  filter(id %in% coded$id) |> transmute(id, f_relevant = as.logical(relevant), f_emotion = emotion, f_arousal = as.numeric(arousal),
                                        f_topics = flat(strsplit(ifelse(is.na(topics), "", topics), ";\\s*")))
full_tg <- read_csv(file.path(data_dir, "targets.csv"), col_types = cols(.default = "c")) |> group_by(id) |>
  summarise(f_targets = paste(sort(unique(target)), collapse = "; "), .groups = "drop")
cmp <- coded |> filter(valid) |> inner_join(full_codes, by = "id") |> left_join(full_tg, by = "id") |>
  mutate(f_targets = coalesce(f_targets, ""), rel = relevant %in% TRUE & f_relevant %in% TRUE)
agreement <- cmp |> group_by(source) |>
  summarise(texts = n(), relevant = mean(relevant == f_relevant),
            topics = mean((topics == f_topics)[rel]), targets = mean((targets == f_targets)[rel]),
            emotion = mean((emotion == f_emotion)[rel]), arousal_within_10 = mean((abs(arousal - f_arousal) <= 10)[rel]), .groups = "drop")
write_csv(agreement, file.path(out, "2_agreement_with_full_run.csv"))
cat(sprintf("2. Answers: %d texts, %.0f%% valid; problems: %s\n", n_distinct(coded$id), 100 * mean(coded$valid),
            { pr <- names(sort(table(unlist(strsplit(na.omit(coded$problems), "; "))), decreasing = TRUE))
              if (length(pr)) paste(pr, collapse = ", ") else "none" }))
print(as.data.frame(agreement |> mutate(across(where(is.double), ~ round(.x, 3)))), row.names = FALSE)

# ============================================================================ 3. validation and model selection
#
# Gold standard: 150 texts drawn across the sample's cells (scripts/04_hand_sample.R) and hand-coded by Rehan with
# the codebook; recoded after round 1 for codebook v2 (data/llm/hand_codes.csv). Each candidate model coded every text
# three times with the same prompt (round 2: with and without the reasoning fields). Quality per run, against the hand
# codes, on the texts the hand coder marked as about AI:
#   topics, targets   micro-F1 over the label sets (a model that says "not about AI" gets no labels: misses)
#   emotion           macro-F1 over the 11 codes, accuracy, Cohen's kappa
#   valence, arousal  the model's number in the hand codes' five bands: exact band, and within one band
#   score             mean of topic micro-F1, target micro-F1 and emotion macro-F1, averaged over the three runs
# Cost: tokens used x the model's prices, projected to the full run at batch prices. Choice: the cheapest model
# whose score reaches 0.6; the Pareto frontier marks the models no other model beats on both score and cost.

settings <- fromJSON(file.path(data_dir, "settings.json"))
full_n <- settings$full_n
threshold <- 0.6
score_metrics <- c("topics_micro_f1", "targets_micro_f1", "emotion_macro_f1")
VAL_BANDS <- codes("valence"); ARO_BANDS <- codes("arousal")
OLD_BANDS <- c(`very low` = 1, low = 2, neutral = 3, high = 4, `very high` = 5)   # band labels used before 6 Dec
norm_band <- function(x, bands) {
  x <- tolower(trimws(as.character(x))); i <- match(x, bands)
  old <- is.na(i) & x %in% names(OLD_BANDS); i[old] <- OLD_BANDS[x[old]]; bands[i]
}
val_band <- function(v) as.character(cut(v, c(-Inf, -0.6, -0.2, 0.2, 0.6, Inf), labels = VAL_BANDS, right = FALSE))
aro_band <- function(a) as.character(cut(a, c(-Inf, 20, 40, 60, 80, Inf), labels = ARO_BANDS, right = FALSE))

sheet <- read_csv(file.path(data_dir, "hand_codes.csv"), col_types = cols(.default = "c"), na = c("", "NA")) |>
  mutate(across(everything(), trimws)) |> filter(!is.na(ai_relevant))
tf <- function(x) ifelse(is.na(x), NA, tolower(as.character(x)) %in% c("true", "1", "yes"))
codes_of <- function(df, cols) lapply(seq_len(nrow(df)), function(i) {
  v <- unlist(df[i, intersect(cols, names(df))], use.names = FALSE); unique(v[!is.na(v) & nzchar(v)])
})
gold <- tibble(
  id = sheet$id, relevant = tf(sheet$ai_relevant),
  topics = codes_of(sheet, paste0("topic_", 1:3)), targets = codes_of(sheet, paste0("target_", 1:3)),
  valence = lapply(seq_len(nrow(sheet)), function(i) {
    t <- unlist(sheet[i, paste0("target_", 1:3)]); v <- unlist(sheet[i, paste0("valence_", 1:3)])
    ok <- !is.na(t) & !is.na(v); setNames(norm_band(v[ok], VAL_BANDS), t[ok])
  }),
  emotion = sheet$emotion, emotion_targets = codes_of(sheet, paste0("emotion_target_", 1:2)),
  arousal = norm_band(sheet$arousal, ARO_BANDS), seeks_information = tf(sheet$seeks_information), anti_ai_insult = tf(sheet$anti_ai_insult))

# One saved answer (model, run, text) -> codes, bands and tokens
parse_one <- function(r) {
  base <- list(id = r$id, model = r$model, iteration = r$iteration, ok = isTRUE(r$ok), input_tokens = r$input_tokens %||% NA,
               output_tokens = r$output_tokens %||% NA, valid = FALSE)
  if (!isTRUE(r$ok)) return(base)
  x <- tryCatch(fromJSON(r$content, simplifyVector = FALSE), error = function(e) NULL)
  if (is.null(x)) return(base)
  tg <- vapply(x$targets %||% list(), function(t) t$target %||% NA_character_, "")
  vl <- vapply(x$targets %||% list(), function(t) as.numeric(t$valence %||% NA), 0)
  et <- vapply(x$emotion$targets %||% list(), function(t) t$target %||% NA_character_, "")
  modifyList(base, list(valid = TRUE, relevant_m = isTRUE(x$ai_relevant$value),
    topics_m = list(unique(unlist(x$topics$labels %||% list()))), targets_m = list(unique(tg[!is.na(tg)])),
    valence_m = list(setNames(val_band(vl), tg)), emotion_m = x$emotion$label %||% NA_character_,
    emotion_targets_m = list(unique(et[!is.na(et)])), arousal_m = aro_band(as.numeric(x$arousal$value %||% NA)),
    seeks_information_m = isTRUE(x$flags$seeks_information), anti_ai_insult_m = isTRUE(x$flags$anti_ai_insult),
    proposed_new_topic = x$topics$proposed_new_topic %||% NA_character_))
}

# Agreement measures
set_f1 <- function(g, p) {                                         # micro-F1 over label sets
  if (!length(g)) return(NA_real_)
  tp <- sum(mapply(function(a, b) length(intersect(a, b)), g, p)); fp <- sum(lengths(p)) - tp; fn <- sum(lengths(g)) - tp
  if (tp + fp + fn == 0) return(NA_real_); 2 * tp / (2 * tp + fp + fn)
}
macro_f1_sets <- function(g, p) {                                  # F1 per label, averaged over labels
  labs <- unique(c(unlist(g), unlist(p))); if (!length(labs)) return(NA_real_)
  mean(vapply(labs, function(l) set_f1(lapply(g, function(x) intersect(x, l)), lapply(p, function(x) intersect(x, l))), 0))
}
kappa <- function(a, b) {                                          # Cohen's kappa
  ok <- !is.na(a) & !is.na(b); a <- a[ok]; b <- b[ok]; if (!length(a)) return(NA_real_)
  po <- mean(a == b); pe <- sum(vapply(union(a, b), function(l) mean(a == l) * mean(b == l), 0))
  if (pe == 1) NA_real_ else (po - pe) / (1 - pe)
}
band_agree <- function(g, p, bands, within = 0) {                   # same band (or within one band)
  ok <- !is.na(g) & !is.na(p); if (!any(ok)) return(NA_real_); mean(abs(match(g[ok], bands) - match(p[ok], bands)) <= within)
}
score_run <- function(d) {
  d <- left_join(gold, d, by = "id")
  answered <- d$valid %in% TRUE
  rel <- d$relevant
  none <- function(v) ifelse(answered & d$relevant_m %in% TRUE, v, list(character()))   # no answer or "not AI": no labels
  tp <- none(d$topics_m); tg <- none(d$targets_m)
  em <- ifelse(answered & d$relevant_m %in% TRUE, d$emotion_m, NA)
  vp <- do.call(rbind, lapply(which(rel & answered), function(i) {
    g <- d$valence[[i]]; p <- d$valence_m[[i]]; t <- intersect(names(g), names(p))
    if (length(t)) data.frame(g = unname(g[t]), p = unname(p[t])) else NULL
  }))
  tibble(texts = nrow(d), answered = sum(answered), relevant_accuracy = mean(d$relevant == d$relevant_m, na.rm = TRUE),
         topics_micro_f1 = set_f1(d$topics[rel], tp[rel]), targets_micro_f1 = set_f1(d$targets[rel], tg[rel]),
         emotion_accuracy = mean(d$emotion[rel] == em[rel], na.rm = TRUE),
         emotion_macro_f1 = macro_f1_sets(lapply(d$emotion[rel], function(x) if (is.na(x)) character() else x),
                                          lapply(em[rel], function(x) if (is.na(x)) character() else x)),
         emotion_kappa = kappa(d$emotion[rel], em[rel]),
         valence_band_exact = if (is.null(vp)) NA_real_ else band_agree(vp$g, vp$p, VAL_BANDS),
         valence_band_within_one = if (is.null(vp)) NA_real_ else band_agree(vp$g, vp$p, VAL_BANDS, 1),
         arousal_band_exact = band_agree(d$arousal[rel], d$arousal_m[rel], ARO_BANDS),
         arousal_band_within_one = band_agree(d$arousal[rel], d$arousal_m[rel], ARO_BANDS, 1),
         input_tokens = sum(d$input_tokens, na.rm = TRUE), output_tokens = sum(d$output_tokens, na.rm = TRUE))
}

# Score every model and run of one variant; the choice and the Pareto frontier
select_models <- function(variant) {
  files <- list.files(file.path(data_dir, "round2", variant), "\\.jsonl$", recursive = TRUE, full.names = TRUE)
  if (!length(files)) return(NULL)
  recs <- unlist(lapply(files, function(f) lapply(readLines(f, warn = FALSE, encoding = "UTF-8"), fromJSON, simplifyVector = FALSE)),
                 recursive = FALSE)
  recs <- Filter(function(r) r$model %in% models$model[tolower(models$include) == "yes"], recs)   # models still offered
  pred <- bind_rows(lapply(recs, function(r) as_tibble(lapply(parse_one(r), function(v) if (is.list(v)) v else v)))) |>
    filter(id %in% gold$id) |> group_by(model, iteration, id) |> slice_tail(n = 1) |> ungroup()
  by_run <- pred |> group_by(model, iteration) |> group_modify(~ score_run(.x)) |> ungroup() |>
    mutate(score = rowMeans(across(all_of(score_metrics)), na.rm = TRUE)) |>
    left_join(models |> select(model, batch_input_per_m, batch_output_per_m), by = "model") |>
    mutate(projected_full_run_batch = if_else(answered > 0, full_n * ((input_tokens / answered) * batch_input_per_m +
                                                  (output_tokens / answered) * batch_output_per_m) / 1e6, NA_real_))
  sel <- by_run |> group_by(model) |>
    summarise(runs = n(), score_min = min(score), score_max = max(score),
              across(c(score, relevant_accuracy:arousal_band_within_one, projected_full_run_batch), ~ mean(.x, na.rm = TRUE)),
              .groups = "drop") |>
    mutate(variant = variant, meets_threshold = score >= threshold) |> arrange(projected_full_run_batch)
  sel <- mutate(sel, across(where(is.double), ~ ifelse(is.nan(.x) | is.infinite(.x), NA_real_, .x)))
  sel$pareto_frontier <- vapply(seq_len(nrow(sel)), function(i) {     # models with no usable answers are left off
    if (is.na(sel$score[i]) || is.na(sel$projected_full_run_batch[i])) return(FALSE)
    o <- sel[-i, ][!is.na(sel$score[-i]) & !is.na(sel$projected_full_run_batch[-i]), ]
    !any(o$score > sel$score[i] & o$projected_full_run_batch <= sel$projected_full_run_batch[i]) &&
      !any(o$score >= sel$score[i] & o$projected_full_run_batch < sel$projected_full_run_batch[i])
  }, TRUE)
  sel$meets_threshold <- sel$meets_threshold %in% TRUE
  sel$chosen <- sel$model %in% sel$model[sel$meets_threshold][1]
  write_csv(by_run, file.path(out, "model_selection", sprintf("3_metrics_by_run_%s.csv", variant)))
  write_csv(sel, file.path(out, "model_selection", sprintf("3_selection_%s.csv", variant)))
  p <- ggplot(sel, aes(projected_full_run_batch, score)) +
    geom_hline(yintercept = threshold, linetype = "dashed", colour = "grey50") +
    geom_errorbar(aes(ymin = score_min, ymax = score_max), width = 0, colour = "grey60") +
    geom_point(aes(colour = pareto_frontier, shape = chosen), size = 3) +
    geom_text(aes(label = model), hjust = -0.12, size = 3) +
    scale_x_log10(labels = label_dollar(), expand = expansion(mult = c(0.05, 0.3))) +
    scale_colour_manual(values = c(`TRUE` = "#1F4E79", `FALSE` = "grey60"), labels = c(`TRUE` = "on the frontier", `FALSE` = "dominated")) +
    scale_shape_manual(values = c(`TRUE` = 17, `FALSE` = 16), breaks = TRUE, labels = c(`TRUE` = "chosen")) +
    labs(x = sprintf("Projected cost of the full run (%s texts, batch prices, log scale)", comma(full_n)),
         y = "Score (mean over runs; bars: min-max)", colour = NULL, shape = NULL,
         title = sprintf("Model selection (%s): quality against the hand codes, and cost", gsub("_", " ", variant)),
         subtitle = sprintf("Score: mean of topic micro-F1, target micro-F1 and emotion macro-F1 over %d hand-coded texts. Dashed: threshold %.1f.",
                            nrow(gold), threshold)) +
    theme_minimal(base_size = 11) + theme(legend.position = "bottom")
  ggsave(file.path(out, "model_selection", sprintf("3_pareto_%s.png", variant)), p, width = 9, height = 6, dpi = 150)
  sel
}
sel <- bind_rows(lapply(c("reasoning", "no_reasoning"), select_models))
if (nrow(sel)) {
  comparison <- sel |> select(model, variant, score, projected_full_run_batch) |>
    pivot_wider(names_from = variant, values_from = c(score, projected_full_run_batch))
  write_csv(comparison, file.path(out, "model_selection", "3_comparison_reasoning_vs_not.csv"))
  cat(sprintf("3. Model selection on %d hand-coded texts (%d about AI):\n", nrow(gold), sum(gold$relevant)))
  print(as.data.frame(sel |> transmute(variant, model, score = round(score, 3), full_run_usd = round(projected_full_run_batch),
                                       frontier = pareto_frontier, chosen)), row.names = FALSE)
  chosen <- sel |> filter(model == m$model, variant == (if (isTRUE(info$reasoning)) "reasoning" else "no_reasoning"))
  if (nrow(chosen)) write_csv(chosen |> pivot_longer(-c(model, variant), names_to = "metric", values_to = "value",
                                                     values_transform = as.character),
                              file.path(out, "model_selection", "3_validation_chosen_model.csv"))
}

# ============================================================================ 4. the full run: weights and estimator
#
# The sample (scripts/07_full_classification.R, config/allocation.csv) was drawn in cells: for 17 focal subreddits,
# their posts and comments by period (by quarter for the fast-growing AI communities); for each of 10 community
# categories, its texts by period. Cell sizes were capped at 1,000 texts, so small cells are fully represented and
# large ones sampled: estimates must be weighted. The two tiers overlap (a category includes its focal subreddits),
# so the analysis uses one combined design in which each population text belongs to one stratum:
#   focal strata      a focal subreddit's posts or comments in a cell: weight N / valid answers in the cell
#   remainder strata  per category and period, the texts outside its focal subreddits: N = the category's N less its
#                     focal subreddits' N, represented by the category-tier texts from the other subreddits
# Category-tier texts drawn from focal subreddits are out of the frame (in_frame FALSE): the focal strata cover them.
# Texts from before a community's start (r/antiai: March 2025; r/accelerate: January 2025) are out too.
# Each text's stratum, N and valid answers come in data/llm/texts.csv (from scripts/full_run_data.R); the weights are
# recomputed here. Estimates: weighted means (shares are means of 0/1 indicators) with Taylor-linearisation standard
# errors for a ratio estimator, the strata above, no finite-population correction (conservative).

texts <- read_csv(file.path(data_dir, "texts.csv"), na = "", col_types = cols(
  .default = "c", in_frame = "l", N = "d", n_valid = "d", valid = "l", relevant = "l", arousal = "d", seeks_information = "l",
  anti_ai_insult = "l", text_valence = "d", valence_ai_technology = "d", valence_ai_companies = "d", n_targets = "i")) |>
  mutate(w = ifelse(valid %in% TRUE & in_frame & n_valid > 0, N / n_valid, NA_real_))
design <- read_csv(file.path(data_dir, "design.csv"), show_col_types = FALSE)
wt <- texts |> filter(!is.na(w)) |> group_by(category, period) |> summarise(W = sum(w), .groups = "drop")
chk <- design |> select(category, period, N_represented) |> left_join(wt, by = c("category", "period")) |> mutate(W = coalesce(W, 0))
cat(sprintf("4. Full run: %s texts, %s valid, %s about AI; weights add up to the population in every category and period: %s\n",
            comma(nrow(texts)), comma(sum(texts$valid %in% TRUE)), comma(sum(texts$valid %in% TRUE & texts$relevant %in% TRUE)),
            if (all(abs(chk$W - chk$N_represented) < 0.5)) "yes" else "NO (see design.csv)"))
keep <- c("id", "tier", "in_frame", "stratum", "w", "subreddit", "category", "broad", "kind", "period", "quarter")
targets <- read_csv(file.path(data_dir, "targets.csv"), col_types = cols(id = "c", target = "c", other_name = "c", valence = "d",
                                                                         times_listed = "i")) |>
  left_join(texts[c(keep, "arousal")], by = "id")

BROAD_ORDER <- c("AI communities", "Tech", "Politics", "State and local", "Environment", "Work and creative", "AskReddit")
CATEGORY_ORDER <- c("AI communities", "Tech", "Politics: general", "Politics: ideological", "Politics: partisan",
                    "Cross-partisan Q&A", "State and local", "Environment", "Work and creative", "General (comparator)")
PERIOD_ORDER <- c("before ChatGPT", "Dec 2022-2023", "2024", "2025", "2026 (Jan-Oct)")
CASE_STUDIES <- c("antiai", "accelerate", "technology")
EMOTION_ORDER <- c("anger", "disgust", "fear", "sadness", "disappointment", "joy", "excitement", "optimism", "relief",
                   "amusement", "none")

# Weighted mean of y over a domain, with a design-based standard error and 95% interval. y: NA outside the domain;
# w: NA out of the frame. The linearised variable z is zero outside the domain, so the variance counts every stratum.
west1 <- function(y, w, stratum) {
  dom <- !is.na(y) & !is.na(w)
  n <- sum(dom)
  if (n == 0) return(c(est = NA_real_, se = NA_real_, lo = NA_real_, hi = NA_real_, n = 0))
  W <- sum(w[dom]); R <- sum(w[dom] * y[dom]) / W
  z <- numeric(length(y)); z[dom] <- w[dom] * (y[dom] - R) / W
  inframe <- !is.na(w)
  zf <- z[inframe]; sf <- stratum[inframe]
  zbar <- ave(zf, sf, FUN = mean)
  ss <- tapply((zf - zbar)^2, sf, sum)
  nh <- tapply(zf, sf, length)
  se <- sqrt(sum(ifelse(nh > 1, nh / (nh - 1) * ss, 0)))
  c(est = R, se = se, lo = R - 1.96 * se, hi = R + 1.96 * se, n = n)
}
# west1 for each group of `by` (columns of d) and each column in ys; domain: a logical vector over d's rows
west <- function(d, ys, by = character(), domain = rep(TRUE, nrow(d))) {
  groups <- if (length(by)) unique(d[by]) else tibble(.all = 1)
  out <- list()
  for (g in seq_len(nrow(groups))) {
    in_g <- if (length(by)) Reduce(`&`, lapply(by, function(b) d[[b]] %in% groups[[b]][g])) else rep(TRUE, nrow(d))
    for (yc in ys) {
      y <- as.numeric(d[[yc]]); y[!(in_g & domain)] <- NA
      e <- west1(y, d$w, d$stratum)
      out[[length(out) + 1]] <- tibble(!!!as.list(groups[g, by, drop = FALSE]), measure = yc, est = e[["est"]], se = e[["se"]],
                                       lo = e[["lo"]], hi = e[["hi"]], n = as.integer(e[["n"]]))
    }
  }
  bind_rows(out)
}
# One 0/1 column per code for a "a; b; c" list column (e.g. topics), named prefix_code
indicator_cols <- function(x, codes, prefix) {
  parts <- strsplit(ifelse(is.na(x), "", x), ";\\s*")
  m <- vapply(codes, function(cd) vapply(parts, function(p) as.numeric(cd %in% p), 0), numeric(length(x)))
  as_tibble(matrix(m, nrow = length(x), dimnames = list(NULL, paste0(prefix, codes))))
}

# ============================================================================ 5. results (as scripts/09_results.R)

fr <- list(texts = texts, targets = targets, codebook = codebook, info = info)
run_dir <- "data/llm (the full run)"
cb_version <- sub("^codebook_(.*)\\.csv$", "\\1", basename(info$codebook %||% "codebook_v2.csv"))
SRC_NOTE <- sprintf(" Coded by %s (LLM classification, codebook %s).", info$model %||% "an LLM", cb_version)
cb <- codebook
cat("5. Results: weighting and estimating\n")
