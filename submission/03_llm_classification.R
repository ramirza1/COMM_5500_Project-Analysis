# 03_llm_classification.R (Analysis #3 of 3)
# This script classifies sample texts using LLMs, assigning them topics,
# discrete emotions, valence, (and targets for emotion/valence)
# and arousal in Reddit discussions about AI.
# The script presents results from model selection (testing and validation
# vs. a hand-coded gold standard sample), and the results from the full run
# which was conducted using claude-haiku-5-5.

# Open the R project and run this script.

# Packages: install.packages(c("dplyr", "tidyr", "readr", "ggplot2", "scales", "jsonlite")); "httr2" for --live;
#           "ggrepel" (optional) keeps scatterplot labels apart
# Live API calls are commented out, so no API key or expenditure is required.
# To run the API, fill in "API_Keys_BLANK.txt" in the docs folder, and rename to
# "API_Keys.txt"

# Input data:
# 1. LLM classification inputs
#  a. LLM_Prompt_v2.md: classification prompt with reasoning
#  b. LLM_Prompt_no_reasoning.md: classification prompt without reasoning
#  c. llm_schema_v2.json: output schema with reasoning fields
#  d. llm_schema_v2_no_reasoning.json: output schema without reasoning fields
#  e. codebook.csv: classification codes and labels

# 2. Model specification and settttings
#  a. llm_models.csv: model specifications and API prices
#  b. run_info.json: specifications and metadata for the full run
#  c. settings.json: model validation settings

# 3. Classification task reproducibility
#  a. replay_texts.csv: sample of texts from the full classification run
#  b. replay_responses.jsonl: corresponding raw API responses

# 4. Model validation and selection
#  a. hand_codes.csv: manually coded validation texts (copied from `hand_coding_revised.xlsx`)
#  b. round2/: saved candidate model responses for validation

# 5. Full classification results and sampling design
#  a. texts.csv: full text-level classification results
#  b.  targets.csv: target-level classification results
#  c. design.csv: population counts for the sampling design

# Output data
# Example LLM API request (what the model actually sees)
# Sample classifications and reproducibility checks
# Model validations and selection statistics
# Weighted estimates of topic prevalence, targets, valence, arousal, and discrete emotions
# Tables and figures

# Load libraries
library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(scales)
library(jsonlite)

# Set input and output directories

data_dir <- "data/llm"
out <- "outputs/llm"

# check input directory exists
if (!dir.exists(data_dir)) {
  stop("Input data directory not found.")
}

# create output directories
for (d in c("tables", "figures", "model_selection")) {
  dir.create(file.path(out, d),
             recursive = TRUE,
             showWarnings = FALSE)
}

# General setting and helpers

MIN_N <- 30    # minimum number of observations in a cell for displaying heatmap estimates
`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a # Fallback value when an object is null or empty
t0 <- Sys.time() # Records start-time for reporting run-time

## LLM classification request

# import key objects and select model
info <- fromJSON(file.path(data_dir, "run_info.json"))  # metadata about the full classification run
codebook <- read_csv(file.path(data_dir, "codebook.csv"), show_col_types = FALSE) # codebook contains permitted classification categories and labels
models <- read_csv(file.path(data_dir, "llm_models.csv"), # Candidate models
                   col_types = cols(.default = "c"),
                   na = character()) %>%
  mutate(across(c(input_per_m, # prices - convert to numerical value
                  output_per_m,
                  batch_input_per_m,
                  batch_output_per_m), as.numeric))
# Get specifications for the model used in the full classification run from the metadata
# (this is claude-haiku-5-5)
m <- models %>% filter(model == info$model)

nrow(m) #check only one model
m$model # Check model selected

# set up codes retrieval function
codes <- function(f) codebook$code[codebook$field == f] # this is a function
# that retrieves all codes for a specific dimension being classified
codes("topic")
codes("target")
codes("emotion")
codes("valence")
codes("arousal")

# Import the two versions of the LLM classification prompt
# "Reasoning" means the model provides written justifications
# which increases output token consumption and associated costs
# The "no reasoning" model returns classification results without written justification
prompt_reasoning <- paste(
  readLines(file.path(data_dir, "LLM_Prompt_v2.md"),
            encoding = "UTF-8"),
  collapse = "\n"
)

prompt_no_reasoning <- paste(
  readLines(file.path(data_dir, "LLM_Prompt_no_reasoning.md"),
            encoding = "UTF-8"),
  collapse = "\n"
)


# Import the corresponding structured output schemas - the LLMs should produce output in line with these schemas

schema_reasoning <- fromJSON(
  file.path(data_dir, "llm_schema_v2.json"),
  simplifyVector = FALSE
)

schema_no_reasoning <- fromJSON(
  file.path(data_dir, "llm_schema_v2_no_reasoning.json"),
  simplifyVector = FALSE
)

# Select the prompt and schema used in the full classification run
# both prompts (with and without reasoning) were evaluated during model selection
# "No reasoning" was sslected for the full run based on reaching the pareto frontier
# and projected API costs
prompt <- prompt_no_reasoning
schema_full <- schema_no_reasoning

# Remove numerical bounds for API compatibility (e..g, that valence lies between -1 and 1)
# These are removed from the scheme, but still communicated through the prompt
strip_bounds <- function(x) {
  if (!is.list(x)) return(x)
  nm <- if (is.null(names(x))) rep("", length(x)) else names(x)
  lapply(x[!nm %in% c("minimum", "maximum")], strip_bounds)
}

# Converts modified R list from above back into JSON for the API request

schema_json <- structure(as.character(toJSON(strip_bounds(schema_full$schema),
                                             auto_unbox = TRUE,
                                             null = "null")),
                         class = "json")

# The user message: the text as JSON, as the prompt's examples show it
# converts each text observation into JSON message with subreddit name, type of text, title (if a submission), comment text
user_message <- function(it) as.character(toJSON(
  list(subreddit = it$subreddit, #subreddit name
       kind = it$kind, # submission/comment
       title = if (is.na(it$title)) NULL else it$title, # title (for submission)
       text = it$text), # comment text
  auto_unbox = TRUE,
  null = "null"))

# Construct API request. This combines the model settings, system prompt, user message, and output scheme into one request
# this only constructs the request, it does not call the API
# This caches the prompt, so it's the same for every text.

build_body <- function(it) list( # defines function - "it" is individual text, list puts together the needed components
  model = m$api_model, # chosen model
  max_tokens = as.integer(m$max_tokens), # cap on tokens permitted (4,000 for haiku-5-5)
  system = list(list(type = "text", # complete classification prompt,
                     text = prompt,
                     cache_control = list(type = "ephemeral"))), # prompt caching, temporary - substantially reduces
  # token costs since we don't need to resend the prompt every time, just once per batch
  messages = list(list(role = "user", # supplies individaul REddit text to be classified
                       content = user_message(it))), # user message contains subreddit / comment vs post / title (if relevant) / text
  output_config = list(format = list(type = "json_schema",  # structured output format
                                     schema = schema_json)) # using scheme we provided
)

# generates example request (batch of 200 texts)
replay_texts <- read_csv(
  file.path(data_dir, "replay_texts.csv"),
  col_types = cols(.default = "c")
)

#constructs an example batch API request
example <- list(
  custom_id = replay_texts$id[1],  # content provided by replay texts, starting at line 1
  params = build_body(replay_texts[1, ])
) # constructed API request using the replay texts entry

# Write the example request to a JSON
writeLines(as.character(toJSON(example,
                               auto_unbox = TRUE,
                               null = "null",
                               json_verbatim = TRUE,
                               pretty = TRUE)),
           file.path(out, "1_request_example.json"),
           useBytes = TRUE)

# Print in console - the model, size of prompt, and schema. No API
cat(sprintf("1. Request: %s, prompt %s characters, schema %d fields; example written (no API key used)\n",
            m$api_model, comma(nchar(prompt)), length(schema_full$schema$properties)))

## Parsing LLM responses

# The batch API's results, one JSON line per text: {"custom_id", "result": {"type": "succeeded", "message": {...}}}
read_batch_line <- function(l) { # Set up function to read batched responses - each line is the response for an indivdual text
  x <- fromJSON(l, simplifyVector = FALSE) # convert to nested R list while preserving JSON structure
  r <- list(id = x$custom_id, # get a response record with id of the text
            ok = FALSE,  # whether API request succeeded
            content = NA_character_, # Actual LLM-generated classification
            error = NA_character_, # Error message if request failed
            stop = NA_character_) # reason model stopped generating output

  # checks if API request succeeded - if it does not retrieves error
  if (!identical(x$result$type, "succeeded"))
    return(modifyList(r, list(
      error = x$result$error$error$message %||%
        x$result$error$message %||%
        x$result$type
    )))

  msg <- x$result$message # extract successful API results

  # Updates fields in the original record
  modifyList(r, list(ok = TRUE,  # API request succeeded
                     stop = msg$stop_reason %||% NA_character_, # why model stopped generating output
                     content = paste( # combine text blocks into single string containing the classification
                       vapply( # extract text
                         Filter(function(p) identical(p$type, "text"), msg$content), # retain only text content
                         function(p) p$text,
                         ""
                       ),
                       collapse = ""
                     )
  ))
}

# apply this function to all other already saved responses
answers <- bind_rows(
  lapply(
    readLines(file.path(data_dir, "replay_responses.jsonl"),
              warn = FALSE,
              encoding = "UTF-8"),
    function(l) as_tibble(read_batch_line(l))
  )
) %>%
  mutate(source = "batch API (saved)",
         order = row_number())

# Live API classification (disabled for submission)
# Code retained to demonstrate this API request infrastructure
# Running this block requires an Anthropic API key and costs money
# The analysis below uses saved API coded responses.

#  if (!requireNamespace("httr2", quietly = TRUE)) stop("--live needs httr2: install.packages(\"httr2\")")
#  key <- Sys.getenv("ANTHROPIC_API_KEY")
#  if (!nzchar(key)) stop("--live needs an Anthropic API key in the ANTHROPIC_API_KEY environment variable")
#  send <- head(replay_texts, live_n)
#  cat(sprintf("   sending %d texts to %s ...\n", nrow(send), m$api_model))
#  live <- bind_rows(lapply(seq_len(nrow(send)), function(i) {
#    resp <- httr2::request("https://api.anthropic.com/v1/messages") %>%
#      httr2::req_headers(`x-api-key` = key, `anthropic-version` = "2023-06-01") %>%
#      httr2::req_body_json(build_body(send[i, ]), auto_unbox = TRUE, null = "null", json_verbatim = TRUE) %>%
#      httr2::req_retry(max_tries = 4) %>% httr2::req_error(is_error = function(r) FALSE) %>% httr2::req_perform()
#    b <- httr2::resp_body_json(resp)
#    if (httr2::resp_status(resp) >= 400) return(tibble(id = send$id[i], ok = FALSE, error = b$error$message %||% "HTTP error"))
#    tibble(id = send$id[i], ok = TRUE, stop = b$stop_reason %||% NA_character_,
#           content = paste(vapply(Filter(function(p) identical(p$type, "text"), b$content), function(p) p$text, ""), collapse = ""))
#  }))
#  answers <- bind_rows(answers, live %>% mutate(source = "live", order = row_number() + nrow(answers)))

# Parse and check an answer against the codebook. Unknown codes or a broken rule are listed as problems; an answer
# that is JSON with every field present is valid (as in the full run)

# Create template to fill in
parse_answer <- function(content) {
  out <- list(valid = FALSE,
              problems = NA_character_,
              relevant = NA,
              topics = character(),
              proposed_new_topic = NA_character_,
              targets = tibble(target = character(),
                               other_name = character(),
                               valence = numeric()),
              emotion = NA_character_,
              emotion_targets = character(),
              arousal = NA_real_,
              seeks_information = NA,
              anti_ai_insult = NA)


  # check whether response can be parsed as JSON
  x <- tryCatch(fromJSON(content,
                         simplifyVector = FALSE),
                error = function(e) NULL)
  if (is.null(x) || !is.list(x)) {
    out$problems <- "not JSON"; return(out)
  }

  # Whether AI relevance has been classified as a single logical value
  rel <- x$ai_relevant$value
  if (!is.logical(rel) || length(rel) != 1) {
    out$problems <- "no ai_relevant"; return(out)
  }

  # Whether the text is AI-relevant
  out$relevant <- rel
  if (!rel) {
    out$valid <- TRUE; return(out)
  }

  # extract assigned topics
  tp <- unique(as.character(
    unlist(x$topics$labels %||% list()))
  )

  # Extract valence and target
  tg <- bind_rows(lapply(x$targets %||% list(), function(t)
    tibble(
      target = t$target %||% NA_character_,
      other_name = t$other_name %||% NA_character_,
      valence = as.numeric(t$valence %||% NA))))
  if (!nrow(tg)) tg <- out$targets

  # Extract target to which emotion is directed
  et <- unique(vapply(x$emotion$targets %||% list(),
                      function(t) t$target %||% NA_character_, "")
  )

  # dominant discret emotion
  em <- x$emotion$label %||% NA_character_

  # text-level arousal score
  aro <- as.numeric(x$arousal$value %||% NA)

  # Check compliance with codebook - responses should match the schema
  probs <- c(if (is.null(x$topics) || is.null(x$emotion) || is.null(x$arousal) || is.null(x$flags)) "missing field",
             if (any(!tp %in% codes("topic"))) "unknown topic", if (any(!tg$target %in% codes("target"))) "unknown target",
             if (!is.na(em) && !em %in% codes("emotion")) "unknown emotion",
             if (any(!et %in% tg$target)) "emotion target not among targets",
             if (identical(em, "none") && length(et)) "emotion none with a target",
             if (any(!is.na(tg$valence) & (tg$valence < -1 | tg$valence > 1))) "valence out of range",
             if (!is.na(aro) && (aro < 0 || aro > 100)) "arousal out of range")

  # Assemble and return parsed classification
  new <- list(valid = !"missing field" %in% probs, #recorded as invalid, but the analysis continues
              problems = if (length(probs)) paste(probs, collapse = "; ") else NA_character_,
              topics = tp, proposed_new_topic = x$topics$proposed_new_topic %||% NA_character_, targets = tg,
              emotion = em, emotion_targets = et, arousal = aro,
              seeks_information = isTRUE(x$flags$seeks_information), anti_ai_insult = isTRUE(x$flags$anti_ai_insult))
  out[names(new)] <- new
  out
}

# parse responses and construct a diagnosis
parsed <- lapply(seq_len(nrow(answers)), function(i)
  if (isTRUE(answers$ok[i])) parse_answer(answers$content[i]) else
    modifyList(parse_answer("x"),
               list(problems = paste("failed:", answers$error[i])))
)
answers$valid <- vapply(parsed, function(p) p$valid, TRUE)

# Convert multilabel classifications into standardized strings
flat <- function(v) vapply(v, function(s) paste(sort(unique(s)), collapse = "; "), "")

# Construct dataframe
coded <- answers %>%
  transmute(
    source, id, order, valid, ok,
    problems = vapply(parsed, function(p) p$problems, ""),
    relevant = vapply(parsed, function(p) p$relevant, NA),
    topics = flat(lapply(parsed, `[[`, "topics")),
    targets = flat(lapply(parsed, function(p) p$targets$target)),
    emotion = vapply(parsed, function(p) p$emotion, ""),
    arousal = vapply(parsed, function(p) p$arousal, 0))

# remove duplicate responses
coded <- coded %>% arrange(
  source, id, desc(valid), desc(order)) %>%
  group_by(source, id) %>%
  slice(1) %>%
  ungroup()

# write to file
write_csv(coded, file.path(out, "2_answers_sample.csv"), na = "")

# Compare consistency with full run

# Import results from the full run
full_codes <- read_csv(file.path(data_dir, "texts.csv"),
                       col_types = cols(.default = "c")) %>%
  filter(id %in% coded$id) %>%
  transmute(id,
            f_relevant = as.logical(relevant),
            f_emotion = emotion,
            f_arousal = as.numeric(arousal),
            f_topics = flat(strsplit(ifelse(is.na(topics), "", topics), ";\\s*"))
  )
full_tg <- read_csv(file.path(data_dir, "targets.csv"),
                    col_types = cols(.default = "c")) %>%
  group_by(id) %>%
  summarise(f_targets = paste(sort(unique(target)), collapse = "; "),
            .groups = "drop")


# join two classification sets - the full run codes and and sample codes
cmp <- coded %>% filter(valid) %>%
  inner_join(full_codes, by = "id") %>%
  left_join(full_tg, by = "id") %>%
  mutate(
    f_targets = coalesce(f_targets, ""),
    rel = relevant %in% TRUE & f_relevant %in% TRUE
  )

# Calculate agreement between classifications
agreement <- cmp %>% group_by(source) %>%
  summarise(texts = n(), # number of texts
            relevant = mean(relevant == f_relevant), # Identical AI relevance classification
            topics = mean((topics == f_topics)[rel]), # Identical set of assigned topics
            targets = mean((targets == f_targets)[rel]), # Identical set of evaluated targets
            emotion = mean((emotion == f_emotion)[rel]), # Identical discrete emotions
            arousal_within_10 = mean((abs(arousal - f_arousal) <= 10)[rel]), # Arousal within 10 points
            .groups = "drop")
write_csv(agreement, file.path(out, "2_agreement_with_full_run.csv")) # write agreement to CSV

# Count unique texts and calculate classification validity rate
n_texts <- n_distinct(coded$id)
valid_rate <- mean(coded$valid)

# Identify and count classification problems
problem_counts <- sort(
  table(unlist(strsplit(na.omit(coded$problems), "; "))),
  decreasing = TRUE
)

# Display summary statistics
cat(sprintf("Number of texts: %d\n", n_texts))
cat(sprintf("Valid classifications: %.2f%%\n", 100 * valid_rate))

print(problem_counts)
sum(!is.na(coded$problems))

# Display agreement with full-run classifications
print(agreement)

## validation and model selection

# Models are compared a hand-coded gold standard of 150 texts drawn through stratified sampling
# `scripts/04_hand_sample.R`
# Each candidate model coded every text three times with the prompt
# (round 2: with and without the reasoning fields)

# Quality metrics per run against the hand coded sample, on AI-relevant texts:
#   topics, targets   micro-F1 over the label sets (a model that says "not about AI" gets no labels: misses)
#   emotion           macro-F1 over the 11 codes, accuracy, Cohen's kappa
#   valence, arousal  the model's number in the hand codes' five bands: exact band, and within one band
#   score             mean of topic micro-F1, target micro-F1 and emotion macro-F1, averaged over the three runs
# Cost: tokens used x the model's prices, projected to the full run at batch prices.
# Choose the cheapest model whose score reaches 0.6;
# the Pareto frontier marks the models no other model beats on both score and cost.

# set model validation settings
settings <- fromJSON(file.path(data_dir, "settings.json")) # settings files
full_n <- settings$full_n
threshold <- 0.6

score_metrics <- c("topics_micro_f1", "targets_micro_f1", "emotion_macro_f1") # decide on metrics

# standardize valence and arousal bands
VAL_BANDS <- codes("valence"); ARO_BANDS <- codes("arousal")
OLD_BANDS <- c(`very low` = 1, low = 2, neutral = 3, high = 4, `very high` = 5)   # old bands mapped to hand coding

norm_band <- function(x, bands) {
  x <- tolower(trimws(as.character(x))); i <- match(x, bands)
  old <- is.na(i) & x %in% names(OLD_BANDS); i[old] <- OLD_BANDS[x[old]]; bands[i]
}

val_band <- function(v) as.character(cut(v, c(-Inf, -0.6, -0.2, 0.2, 0.6, Inf), labels = VAL_BANDS, right = FALSE))
aro_band <- function(a) as.character(cut(a, c(-Inf, 20, 40, 60, 80, Inf), labels = ARO_BANDS, right = FALSE))


# import hand coding classifications
sheet <- read_csv(file.path(data_dir, "hand_codes.csv"),
                  col_types = cols(.default = "c"),
                  na = c("", "NA")) %>%
  mutate(across(everything(), trimws)) %>%
  filter(!is.na(ai_relevant))

tf <- function(x) ifelse(is.na(x), NA, # standardize true/ false representations
                         tolower(as.character(x)) %in% c("true", "1", "yes")
)

codes_of <- function(df, cols) # combine multiple classification codes into one set
  lapply(seq_len(nrow(df)), function(i) {
    v <- unlist(df[i, intersect(cols, names(df))],
                use.names = FALSE);
    unique(v[!is.na(v) & nzchar(v)])
  })

# construct human-coded reference dataset as standardized dataframe
gold <- tibble(
  id = sheet$id,
  relevant = tf(sheet$ai_relevant),
  topics = codes_of(sheet, paste0("topic_", 1:3)),
  targets = codes_of(sheet, paste0("target_", 1:3)),
  valence = lapply(seq_len(nrow(sheet)), function(i) {
    t <- unlist(sheet[i, paste0("target_", 1:3)]);
    v <- unlist(sheet[i, paste0("valence_", 1:3)])
    ok <- !is.na(t) & !is.na(v);
    setNames(norm_band(v[ok], VAL_BANDS), t[ok])
  }),
  emotion = sheet$emotion,
  emotion_targets = codes_of(sheet, paste0("emotion_target_", 1:2)),
  arousal = norm_band(sheet$arousal, ARO_BANDS),
  seeks_information = tf(sheet$seeks_information),
  anti_ai_insult = tf(sheet$anti_ai_insult))

# Parse candidate model responses
parse_one <- function(r) {
  base <- list(id = r$id,
               model = r$model,
               iteration = r$iteration,
               ok = isTRUE(r$ok),
               input_tokens = r$input_tokens %||% NA,
               output_tokens = r$output_tokens %||% NA,
               valid = FALSE
  )

  if (!isTRUE(r$ok)) return(base)

  x <- tryCatch(fromJSON(r$content, simplifyVector = FALSE),
                error = function(e) NULL
  )

  if (is.null(x)) return(base)

  tg <- vapply(x$targets %||% list(),
               function(t) t$target %||% NA_character_, "")

  vl <- vapply(x$targets %||% list(),
               function(t) as.numeric(t$valence %||% NA), 0)

  et <- vapply(x$emotion$targets %||% list(),
               function(t) t$target %||% NA_character_, "")

  modifyList(base, list(
    valid = TRUE,
    relevant_m = isTRUE(x$ai_relevant$value),
    topics_m = list(unique(unlist(x$topics$labels %||% list()))),
    targets_m = list(unique(tg[!is.na(tg)])),
    valence_m = list(setNames(val_band(vl), tg)),
    emotion_m = x$emotion$label %||% NA_character_,
    emotion_targets_m = list(unique(et[!is.na(et)])),
    arousal_m = aro_band(as.numeric(x$arousal$value %||% NA)),
    seeks_information_m = isTRUE(x$flags$seeks_information),
    anti_ai_insult_m = isTRUE(x$flags$anti_ai_insult),
    proposed_new_topic = x$topics$proposed_new_topic %||% NA_character_))
}

# Agreement measures - define classification performance matrics

# micro-F1 over label sets
set_f1 <- function(g, p) {              # gold standard (g) vs model predictions (p)
  if (!length(g)) return(NA_real_)

  tp <- sum(mapply(function(a, b) length(intersect(a, b)), g, p))
  fp <- sum(lengths(p)) - tp
  fn <- sum(lengths(g)) - tp

  if (tp + fp + fn == 0) return(NA_real_)

  2 * tp / (2 * tp + fp + fn)
}

# Macro F1 per label, averaged over labels
macro_f1_sets <- function(g, p) {
  labs <- unique(c(unlist(g), unlist(p)))

  if (!length(labs)) return(NA_real_)

  mean(vapply(labs, function(l) set_f1(
    lapply(g, function(x) intersect(x, l)),
    lapply(p, function(x) intersect(x, l))
  ), 0))
}

# Cohen's Kappa
kappa <- function(a, b) {                                          # Cohen's kappa
  ok <- !is.na(a) & !is.na(b)

  a <- a[ok]

  b <- b[ok]

  if (!length(a)) return(NA_real_)

  po <- mean(a == b) # observed agreement

  pe <- sum(vapply(union(a, b), function(l)  #expected agreement
    mean(a == l) * mean(b == l), 0))

  if (pe == 1) NA_real_ else (po - pe) / (1 - pe)
}

# Ordinal band agreement
band_agree <- function(g, p, bands, within = 0) { # same band or within one band
  ok <- !is.na(g) & !is.na(p)

  if (!any(ok)) return(NA_real_)

  mean(abs(match(g[ok], bands) -
             match(p[ok], bands)) <= within)
}

# Calculate performance for indidual model runs

score_run <- function(d) {
  d <- left_join(gold, d, by = "id") # every human-coded document remains, even if mode did not classify

  answered <- d$valid %in% TRUE
  rel <- d$relevant

  none <- function(v)
    ifelse(answered & d$relevant_m %in% TRUE,
           v, list(character()))   # no answer or "not AI": no labels

  tp <- none(d$topics_m)
  tg <- none(d$targets_m)

  em <- ifelse(answered & d$relevant_m %in% TRUE,
               d$emotion_m, NA)

  vp <- do.call(rbind, lapply(which(rel & answered), function(i) {
    g <- d$valence[[i]]
    p <- d$valence_m[[i]]
    t <- intersect(names(g), names(p))

    if (length(t))
      data.frame(g = unname(g[t]), p = unname(p[t]))
    else NULL
  }))

  tibble(texts = nrow(d), # available texts
         answered = sum(answered),

         relevant_accuracy = # relevant texts
           mean(d$relevant == d$relevant_m, na.rm = TRUE),

         topics_micro_f1 = set_f1(d$topics[rel], tp[rel]), # topic micro F1

         targets_micro_f1 = set_f1(d$targets[rel], tg[rel]), # topic macro F1

         emotion_accuracy = mean(d$emotion[rel] == em[rel], na.rm = TRUE), # emotion accuracy

         emotion_macro_f1 = macro_f1_sets( # emotion macro F1
           lapply(d$emotion[rel],
                  function(x) if (is.na(x)) character() else x),
           lapply(em[rel], function(x) if (is.na(x)) character() else x)
         ),

         emotion_kappa = kappa(d$emotion[rel], em[rel]), # Emotion Cohen's Kappa

         valence_band_exact =  # valence exact same band (e.g., both negative)
           if (is.null(vp)) NA_real_
         else band_agree(vp$g, vp$p, VAL_BANDS),

         valence_band_within_one =  # valence within one band (e.g., negative vs neutral )
           if (is.null(vp)) NA_real_
         else band_agree(vp$g, vp$p, VAL_BANDS, 1),

         arousal_band_exact = # arousal exact same band (e.g., both low)
           band_agree(d$arousal[rel], d$arousal_m[rel], ARO_BANDS),

         arousal_band_within_one =  # arousal within one band (e.g., low vs moderate)
           band_agree(d$arousal[rel], d$arousal_m[rel], ARO_BANDS, 1),

         input_tokens = sum(d$input_tokens, na.rm = TRUE),
         output_tokens = sum(d$output_tokens, na.rm = TRUE))
}

# Score every model and run of one variant; the choice and the Pareto frontier

# Import and organize saved model responses
select_models <- function(variant) {
  files <- list.files(
    file.path(data_dir, "round2", variant),
    "\\.jsonl$",
    recursive = TRUE,
    full.names = TRUE)

  if (!length(files)) return(NULL)

  recs <- unlist(lapply(files, function(f)
    lapply(readLines(f, warn = FALSE, encoding = "UTF-8"),
           fromJSON, simplifyVector = FALSE)),
    recursive = FALSE)

  recs <- Filter(
    function(r) r$model %in%
      models$model[tolower(models$include) == "yes"],
    recs
  )   # models still offered

  pred <- bind_rows(lapply(recs, function(r)
    as_tibble(parse_one(r)))) %>%
    filter(id %in% gold$id) %>%
    group_by(model, iteration, id) %>%
    slice_tail(n = 1) %>%
    ungroup()

  # Evaluate model runs and calculate projected costs

  by_run <- pred %>%
    group_by(model, iteration) %>%
    group_modify(~ score_run(.x)) %>%
    ungroup() %>%
    mutate(
      score = rowMeans(across(all_of(score_metrics)), na.rm = TRUE)
    ) %>%
    left_join(
      models %>% select(model, batch_input_per_m, batch_output_per_m),
      by = "model"
    ) %>%
    mutate(
      projected_full_run_batch = if_else(
        answered > 0,
        full_n * (
          (input_tokens / answered) * batch_input_per_m +
            (output_tokens / answered) * batch_output_per_m
        ) / 1e6,
        NA_real_
      )
    )

  # Aggregate across model runs

  sel <- by_run %>%
    group_by(model) %>%
    summarise(
      runs = n(),
      score_min = min(score),
      score_max = max(score),
      across(
        c(score, relevant_accuracy:arousal_band_within_one,
          projected_full_run_batch),
        ~ mean(.x, na.rm = TRUE)
      ),
      .groups = "drop"
    ) %>%
    mutate(
      variant = variant,
      meets_threshold = score >= threshold
    ) %>%
    arrange(projected_full_run_batch)

  sel <- mutate(sel, across(where(is.double),
                            ~ ifelse(is.nan(.x) | is.infinite(.x), NA_real_, .x)))

  # Identify pareto frontier and select models
  sel$pareto_frontier <- vapply(seq_len(nrow(sel)), function(i) {

    if (is.na(sel$score[i]) ||
        is.na(sel$projected_full_run_batch[i]))
      return(FALSE)

    o <- sel[-i, ][
      !is.na(sel$score[-i]) &
        !is.na(sel$projected_full_run_batch[-i]), ]

    !any(o$score > sel$score[i] &
           o$projected_full_run_batch <= sel$projected_full_run_batch[i]) &&
      !any(o$score >= sel$score[i] &
             o$projected_full_run_batch < sel$projected_full_run_batch[i])

  }, TRUE)

  sel$meets_threshold <- sel$meets_threshold %in% TRUE

  sel$chosen <- sel$model %in%
    sel$model[sel$meets_threshold][1]

  # Write metrics and selection to file
  write_csv(by_run, file.path(out, "model_selection", sprintf("3_metrics_by_run_%s.csv", variant)))
  write_csv(sel, file.path(out, "model_selection", sprintf("3_selection_%s.csv", variant)))

  # plot model comparison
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

# Compare reasoning vs no-reaosning configurations
sel <- bind_rows(lapply(c("reasoning", "no_reasoning"), select_models))
if (nrow(sel)) {

  comparison <- sel %>%
    select(model, variant, score, projected_full_run_batch) %>%
    pivot_wider(
      names_from = variant,
      values_from = c(score, projected_full_run_batch)
    )

  write_csv(comparison, file.path(
    out, "model_selection", "3_comparison_reasoning_vs_not.csv"
  ))

  # Report in console and save results
  cat(sprintf("3. Model selection on %d hand-coded texts (%d about AI):\n", nrow(gold), sum(gold$relevant)))
  print(as.data.frame(sel %>% transmute(variant, model, score = round(score, 3), full_run_usd = round(projected_full_run_batch),
                                        frontier = pareto_frontier, chosen)), row.names = FALSE)
  chosen <- sel %>% filter(model == m$model, variant == (if (isTRUE(info$reasoning)) "reasoning" else "no_reasoning"))
  if (nrow(chosen)) write_csv(chosen %>% pivot_longer(-c(model, variant), names_to = "metric", values_to = "value",
                                                      values_transform = as.character),
                              file.path(out, "model_selection", "3_validation_chosen_model.csv"))
}

## Sampling design, weights, and statistical estimators for full run

# Import full text-level classifications and calculate sampling weights.
# Each valid, in-frame observation receives a weight equal to the
# population size of its stratum divided by its valid sample size.
# Exclude invalid classifications and observations outside the
# combined analytical sampling frame by assigning missing weights

# The sample was drawn in cells:
# for 17 focal subreddits
# for 10 broader community categories (subreddits were grouped into these categories)
# their comments and posts by period ("before ChatGPT", "Dec 2022-2023", "2024", "2025", "2026 (Jan-Oct)")

# Cell sizes were capped at 1,000 texts (e.g., r/antiai, 2025),
# so small cells are fully represented and large ones sampled
# estimates must be weighted to reflect the subreddit populations
# As the two tiers overlap (a category can include focal subreddits),
#  the analysis uses one combined design in which each population text
# belongs to one stratum:

# To avoid double-counting, divide the population into two non-overlapping strata:
# - focal strata: texts from the 17 focal subreddits, grouped by period and text type.
# - remainder strata: texts from all other subreddits, grouped by category and period.

# Exclude focal subreddit texts drawn through the category-level sample,
# since these communities are already represented by the focal sample.

# For both strata, calculate sampling weights as the population size (N)
# divided by the number of valid sampled classifications.

# Each text's stratum, N and valid answers come in `data/llm/texts.csv`; the weights are recomputed here.

# Sampling weights are calculated as N_h / n_valid_h,
# where N_h is the population size of stratum h and n_valid_h
# is the number of valid, in-frame classifications in that stratum

# Import full classification dataset+ assign character type
texts <- read_csv(file.path(data_dir, "texts.csv"), na = "",
                  col_types = cols(
                    .default = "c",
                    in_frame = "l", # whethre observation belongs to combined analytical sampling frame
                    N = "d", # total texts in the sampling stratum
                    n_valid = "d",  # valid sampled classifications
                    valid = "l",  # whether classification passed basic validity checks
                    relevant = "l",
                    arousal = "d",
                    seeks_information = "l",
                    anti_ai_insult = "l",
                    text_valence = "d",
                    valence_ai_technology = "d",
                    valence_ai_companies = "d",
                    n_targets = "i")) %>%
  mutate(w = ifelse(valid %in% TRUE & in_frame & n_valid > 0,
                    N / n_valid, NA_real_))


# Report full classification sample statistics
cat("Total sampled texts:", comma(nrow(texts)), "\n")

cat("Valid classifications:",
    comma(sum(texts$valid %in% TRUE)), "\n")

cat("Valid AI-relevant classifications:",
    comma(sum(texts$valid %in% TRUE &
                texts$relevant %in% TRUE)), "\n")

# preliminary dataset checks
# Number of texts by subreddit and sampling tier
texts %>%
  count(subreddit, tier)

# Number and proportion of valid classifications
texts %>%
  summarise(
    n_texts = n(),
    n_valid = sum(valid %in% TRUE),
    share_valid = mean(valid %in% TRUE)
  )

# AI relevance by community category (unweighted diagnostic)
texts %>%
  filter(valid %in% TRUE, in_frame %in% TRUE) %>%
  group_by(category) %>%
  summarise(
    n_texts = n(),
    n_relevant = sum(relevant %in% TRUE),
    share_relevant = mean(relevant %in% TRUE),
    .groups = "drop"
  )

design <- read_csv(file.path(data_dir, "design.csv"),
                   show_col_types = FALSE)

# add up sampling weights by category and period
wt <- texts %>%
  filter(!is.na(w)) %>%
  group_by(category, period) %>%
  summarise(W = sum(w), .groups = "drop")

# Compare sampling weights against population counts. If correctly implemented,
# then sum of texts x sample weights should equal population texts for that strata

chk <- design %>%
  select(category, period, N_represented) %>% # population code that should be represented
  left_join(wt, by = c("category", "period")) %>%
  mutate(W = coalesce(W, 0))


# Check that weighted counts reproduce the population counts
chk <- chk %>%
  mutate(
    difference = W - N_represented,
    weights_correct = abs(difference) < 0.5
  )

# Inspect sampling weight checks
print(chk)

# Confirm that all category-period population counts are reproduced
all(chk$weights_correct)

# Export sampling weight checks
write_csv(chk, file.path(out, "tables", "sampling_weight_check.csv"))

# Number of texts retained in the weighted analysis
texts %>%
  summarise(
    n_in_frame = sum(!is.na(w)),
    n_ai_relevant = sum(!is.na(w) & relevant %in% TRUE),
    population_represented = sum(w, na.rm = TRUE)
  )

# Distribution of sampling weights
summary(texts$w)

# check sampling weights within individual strata
# Verify sampling weights within individual strata
stratum_check <- texts %>%
  filter(!is.na(w)) %>%
  group_by(stratum) %>%
  summarise(
    observed_n = n(),
    expected_n = first(n_valid),
    population = first(N),
    weighted_n = sum(w),
    difference = weighted_n - population,
    .groups = "drop"
  )

stratum_check %>%
  filter(abs(difference) >= 0.5 | observed_n != expected_n)

# import target-level classifcations and define analytical settings

keep <- c("id", "tier", "in_frame", "stratum", "w",
          "subreddit", "category", "broad", "kind",
          "period", "quarter")

targets <- read_csv(
  file.path(data_dir, "targets.csv"),
  col_types = cols(
    id = "c",
    target = "c",
    other_name = "c",
    valence = "d",
    times_listed = "i"
  )
) %>%
  left_join(texts[c(keep, "arousal")], by = "id")

# this produces two levels of analysis
# - text level analysis (e.g., arousal is calculated on text level)
# - target-level analyis (e.g., valence and emotion have a target)
# texts can have multiple targets, so sum of weights in target dataset doesn't necessarily
# equal population of texts, because texts can have multiple targets



# Define the ordering of community categories, time periods
# and discrete emotions for subsequent analysis and visualization
# and identifying three case study subreddits

BROAD_ORDER <- c("AI communities", "Tech", "Politics", "State and local", "Environment", "Work and creative", "AskReddit") # broad categories
CATEGORY_ORDER <- c("AI communities", "Tech", "Politics: general", "Politics: ideological", "Politics: partisan", # categories with separate politics categories
                    "Cross-partisan Q&A", "State and local", "Environment", "Work and creative", "General (comparator)")
PERIOD_ORDER <- c("before ChatGPT", "Dec 2022-2023", "2024", "2025", "2026 (Jan-Oct)") # time periods
CASE_STUDIES <- c("antiai", "accelerate", "technology")  # 3 case studies
EMOTION_ORDER <- c("anger", "disgust", "fear", "sadness", "disappointment", "joy", "excitement", "optimism", "relief", # 10 emotions + "none"
                   "amusement", "none")

# define the weighted statistical estimator

# Weighted mean of y over a domain, with a design-based standard error and 95% interval. y: NA outside the domain;
# w: NA out of the frame. The linearised variable z is zero outside the domain, so the variance counts every stratum.


# Estimate weighted population means and proportions,
# accounting for the stratified sampling design.

west1 <- function(y, w, stratum) { # function to define weighted estimate, given
  # outcome (y), weights (w), and stratum

  dom <- !is.na(y) & !is.na(w) # subset of population to estimate outcome
  n <- sum(dom)

  if (n == 0)
    return(c(est = NA_real_, se = NA_real_,
             lo = NA_real_, hi = NA_real_, n = 0))

  # Identify the estimation domain and calculate the weighted mean.


  W <- sum(w[dom]) # sum of weights within domain
  R <- sum(w[dom] * y[dom]) / W # weighted mean calculation

  # Estimate sampling variance using Taylor linearization,
  # retaining all weighted observations in the sampling frame.

  z <- numeric(length(y)) # calculate standard errors (Taylor Linearization) - linearized contribution of each observation
  z[dom] <- w[dom] * (y[dom] - R) / W

  inframe <- !is.na(w)
  zf <- z[inframe] # contributions from observations in the weighted sampling frame
  sf <- stratum[inframe] # corresponding stratum identifiers

  zbar <- ave(zf, sf, FUN = mean) # mean linearized contribution in each stratum
  ss <- tapply((zf - zbar)^2, sf, sum) # within-stratum sum of squared deviations
  nh <- tapply(zf, sf, length) # number of weighted observations within each stratum

  # Return the estimate, design-based standard error,

  se <- sqrt(sum(ifelse(nh > 1, # design-based standard error
                        nh / (nh - 1) * ss, 0)))

  # 95% confidence interval and unweighted sample size

  c(est = R, se = se,  # provide estimate and confidence interval
    lo = R - 1.96 * se,
    hi = R + 1.96 * se,
    n = n)
}

# assumptions for estimator
# - "no finite population correction" - sampling variance may be overestimated if a large proportion of stratum is sampled
# - "single strata contribute zero variance" - uncertainty underestimated for strata with only one sampling unit that are not the full population
# - "normal-approximation intervals" - confidence intervals can extend beyond permissible outcome range
# - "classifications treated as observed outcomes" - confidence intervals do not incorporate LLM classification measurement error

# Wrapper function to calculate weighted estimates for multiple
# outcome variables across specified groups and analytical domains.

# west1 for each group of `by` (columns of d) and each column in ys; domain: a logical vector over d's rows
west <- function(d, ys, by = character(), # d is analytical dataframe, ys is outcome variable name,
                 # by is grouping variable name, domain identifies population of interest
                 domain = rep(TRUE, nrow(d))) {

  groups <- if (length(by)) unique(d[by]) else tibble(.all = 1)

  out <- list()

  for (g in seq_len(nrow(groups))) {

    in_g <- if (length(by))
      Reduce(`&`, lapply(by, function(b)
        d[[b]] %in% groups[[b]][g]))
    else
      rep(TRUE, nrow(d))

    for (yc in ys) {

      y <- as.numeric(d[[yc]])
      y[!(in_g & domain)] <- NA

      e <- west1(y, d$w, d$stratum)

      out[[length(out) + 1]] <- tibble(
        !!!as.list(groups[g, by, drop = FALSE]),
        measure = yc,
        est = e[["est"]],
        se = e[["se"]],
        lo = e[["lo"]],
        hi = e[["hi"]],
        n = as.integer(e[["n"]])
      )
    }
  }

  bind_rows(out)
}

# convert multilabel classifications into binary indicators
# e.g., topics separated by semicolons (ai_art; labor_automation), each get a column with 1/0 binary class
# One 0/1 column per code for a "a; b; c" list column (e.g. topics), named prefix_code
indicator_cols <- function(x, codes, prefix) {

  parts <- strsplit(ifelse(is.na(x), "", x), ";\\s*")

  m <- vapply(codes, function(cd)
    vapply(parts, function(p) as.numeric(cd %in% p), 0),
    numeric(length(x)))

  as_tibble(matrix(
    m,
    nrow = length(x),
    dimnames = list(NULL, paste0(prefix, codes))
  ))
}

## Results - charts and tables

# footer note to specify charts and tables
SRC_NOTE <- paste0(
  " Coded by ", info$model,
  " (LLM classification, codebook v2)."
)

cat("5. Results: weighting and estimating\n") # note we are on results now

# Define classification codes and labels

topic_codes <- codebook$code[codebook$field == "topic"]

topic_label <- setNames(codebook$label[codebook$field == "topic"], topic_codes) # e.g., "Labor and automation"

topic_group <- setNames(codebook$group[codebook$field == "topic"], topic_codes) # e.g., "Work and the economy"

target_codes <- codebook$code[codebook$field == "target"] # e.g., "AI as a technology"

# Rename targets

TARGET_SHORT <- c(ai_technology = "AI technology", ai_products = "AI products", ai_companies = "AI companies",
                  businesses_non_ai = "Businesses (not AI)", government = "Government", foreign_countries = "Foreign countries",
                  data_centers = "Data centers", economic_system = "Economic system", pro_ai_people = "Pro-AI people",
                  anti_ai_people = "Anti-AI people", artists_creators = "Artists and creators", reddit_users = "Reddit users",
                  self = "The writer", other = "Other")
target_label <- function(x) ifelse(x %in% names(TARGET_SHORT), TARGET_SHORT[x], x)

# Extract emotion codes

emotion_codes <- intersect(EMOTION_ORDER, codebook$code[codebook$field == "emotion"])
EMO_LABEL <- setNames(tools::toTitleCase(emotion_codes), emotion_codes)


BANDS <- c("very negative", "negative", "neutral", "positive", "very positive")
# Analysis frames

# worrking dataframe for texts that are AI relevant and validly classified
x <- texts %>% mutate(ai = valid %in% TRUE & relevant %in% TRUE)

# topic and emotion indicators
ind_t <- indicator_cols(x$topics, topic_codes, "t_"); ind_t[!x$ai, ] <- NA
ind_e <- as_tibble(sapply(emotion_codes, function(e) ifelse(x$ai, as.numeric(x$emotion %in% e), NA))); names(ind_e) <- paste0("e_", emotion_codes)
ind_et <- indicator_cols(x$emotion_targets, target_codes, "et_"); ind_et[!x$ai, ] <- NA


# target-specific valence
tv <- targets %>% group_by(id, target) %>% summarise(v = mean(valence, na.rm = TRUE), .groups = "drop") %>%
  pivot_wider(names_from = target, values_from = v, names_prefix = "v_")

# ensure every target has a corresponding columns, even if not identified in the data
for (tc in target_codes) if (!paste0("v_", tc) %in% names(tv)) tv[[paste0("v_", tc)]] <- NA_real_

# combine all calssifications
x <- bind_cols(x, ind_t, ind_e, ind_et) %>%
  left_join(tv, by = "id")

for (tc in target_codes) {
  x[[paste0("has_", tc)]] <- ifelse(
    x$ai,
    as.numeric(!is.na(x[[paste0("v_", tc)]])),
    NA
  )
}

# valence bands and analytical domains
band_of <- function(v) as.character(
  cut(v, c(-Inf, -0.6, -0.2, 0.2, 0.6, Inf),
      labels = BANDS, right = FALSE)
)

x$band_ai <- band_of(x$valence_ai_technology)

for (b in BANDS) {
  x[[paste0("b_", gsub(" ", "_", b))]] <-
    ifelse(is.na(x$band_ai), NA,
           as.numeric(x$band_ai == b))
}

# identify community types and analytical domains
x$outside_ai <- ifelse(
  x$category == "AI communities",
  "AI communities",
  "Outside AI communities"
)

focal_subs <- unique(x$subreddit[x$tier == "focal"])

x$focal_sub <- ifelse(
  x$subreddit %in% focal_subs,
  x$subreddit,
  NA_character_
)

fx <- filter(x, in_frame)

cat_t <- fx
foc <- fx

ai_c <- cat_t$ai
ai_f <- foc$ai & !is.na(foc$focal_sub)

n_cat <- sum(ai_c)
n_foc <- sum(ai_f)

# analytical helper functions - converts varaibles back into original codebook labels
lab_topics <- function(d) d %>% mutate(topic = sub("^t_", "", measure), topic_label = unname(topic_label[topic]),
                                       topic_group = unname(topic_group[topic]))

# estimae results across two populations - all communities and AI communities
scoped <- function(ys, by = character(), domain_extra = TRUE) {

  a <- west(cat_t, ys, by,
            domain = ai_c & domain_extra) %>%
    mutate(scope = "All communities")

  o <- west(cat_t, ys, by,
            domain = ai_c & domain_extra &
              cat_t$category != "AI communities") %>%
    mutate(scope = "Outside AI communities")

  bind_rows(a, o)
}
order_periods <- function(d) d %>% mutate(period = factor(period, PERIOD_ORDER))
y26 <- cat_t$period == "2026 (Jan-Oct)"
# Colours follow the descriptive figures (11_descriptive figures.R): case studies as FORUM_COLS; topic groups as the
# matching community categories (work: yellow, as "Work and creative"; politics: navy; the AI industry: wine); heatmaps
# in the same navy ramp. Valence: red below 0, blue above, grey between.

CASE_COL <- c(antiai = "#882255", accelerate = "#DDAA33", technology = "#4477AA")
SCOPE_COL <- c(`All communities` = "#1F4E79", `Outside AI communities` = "#E07B39")
GROUP_COL <- c(`Work and the economy` = "#DDAA33", `Using AI` = "#CC6677", `AI content and creativity` = "#E07B39",
               `The AI industry and technology` = "#882255", `Politics, law and society` = "#1F4E79")
TOPIC_COL <- c(labor_automation = "#DDAA33", job_hunt = "#A8801A", economy_capitalism = "#7A5C12", education = "#EBCB6B",
               working_with_ai = "#CC6677", coding_with_ai = "#E8A0B4", companion_chatbots = "#9E3D52",
               ai_images_slop = "#E07B39", ai_art = "#A9501C", creative_media = "#F2B27F", ai_social_media = "#6E3510",
               ai_capabilities = "#882255", ai_companies_models = "#C060A8", agi = "#4F1030", humans_vs_machines = "#D79CC8",
               ai_consciousness = "#6B4C9A",
               national_politics = "#1F4E79", pro_anti_debate = "#4477AA", law_regulation = "#88CCEE", data_centers = "#44AA99",
               privacy_surveillance = "#2E6F95", health_medicine = "#117733", military_security = "#333F66",
               disability_accessibility = "#6699CC", clanker_slurs = "#555555")
NEG <- "#B2182B"; POS <- "#2166AC"; MID <- "#9A9A9A"; ARO <- "#333333"; HEAT_LO <- "#F3F6FA"; HEAT_HI <- "#1F4E79"
BAND_COL <- setNames(c("#B2182B", "#EF8A62", "#D9D9D9", "#67A9CF", "#2166AC"), BANDS)
BAND_KEY <- setNames(paste0(BANDS, "\n(", c("-1 to -0.6", "-0.6 to -0.2", "-0.2 to 0.2", "0.2 to 0.6", "0.6 to 1"), ")"), BANDS)
th <- theme_minimal(base_size = 9) +
  theme(panel.grid = element_blank(), plot.title.position = "plot", plot.caption.position = "plot",
        plot.title = element_text(size = 10.5, face = "bold"), plot.subtitle = element_text(size = 8, colour = "grey30"),
        plot.caption = element_text(size = 7, colour = "grey40", hjust = 0), legend.position = "bottom",
        axis.line = element_line(colour = "black", linewidth = 0.3), axis.ticks = element_line(colour = "black", linewidth = 0.3),
        axis.text = element_text(size = 7.5, colour = "grey15"), strip.text = element_text(size = 8.5, hjust = 0, face = "bold"),
        plot.margin = margin(6, 14, 6, 6))

pct <- scales::label_percent(accuracy = 1) # proportions as percentages
rev_f <- function(v) { v <- as.factor(v); factor(v, rev(levels(v))) } # reverse factor ordering for horizontal charts

# relabel periods
PERIOD_LAB <- c(`before ChatGPT` = "before\nChatGPT", `Dec 2022-2023` = "Dec 2022\n-2023", `2024` = "2024", `2025` = "2025",
                `2026 (Jan-Oct)` = "2026\n(Jan-Oct)")

# line breaks for time periods
x_periods <- function(...) scale_x_discrete(labels = function(v) ifelse(v %in% names(PERIOD_LAB), PERIOD_LAB[v], v), ...)

# classify confidence intervals as positive/negative/across zero
sign_col <- function(lo, hi) ifelse(hi < 0, "below 0", ifelse(lo > 0, "above 0", "interval spans 0"))
SIGN_COL <- c(`below 0` = NEG, `interval spans 0` = MID, `above 0` = POS)

# rounds maximum axis value up to a specified increment
ceil_to <- function(v, step) step * ceiling(max(v, na.rm = TRUE) / step - 1e-9)

# note on CIs and point estimates

CI_NOTE <- "Weighted to the population of AI texts; bars show 95% confidence intervals."
PT_NOTE <- "Weighted to the population of AI texts; point estimates (intervals in the tables)."

# manage export of tables and figures - register objects with description of what they contain
registry <- list()
reg <- function(file, what) registry[[length(registry) + 1]] <<- c(file = file, what = what)


# save down tables and figures
save_tbl <- function(d, name, what) { write_csv(d, file.path(out, "tables", paste0(name, ".csv")), na = ""); reg(paste0("tables/", name, ".csv"), what) }
save_fig <- function(p, name, w, h, what) {
  name <- paste0("R", name)                                         # R: results (F*: the descriptive figures)
  ggsave(file.path(out, "figures", paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
  reg(paste0("figures/", name, ".png"), what)
}

# define reusable plotting functions

# proportions as percenages with decimal places
dp <- function(k) function(v) sprintf(paste0("%.", k, "f"), 100 * v)      # heatmap labels: percent, k decimals

# standardized heatmaps
heat <- function(d, x, y, title, subtitle, caption, signed = FALSE, value = "est", label_fun = dp(0),
                 legend = "Share of texts about AI", label_size = 2.4) {
  d <- d %>% mutate(.show = n >= MIN_N, .fill = ifelse(.show, .data[[value]], NA_real_), # suppress heatmap to 30 observations
                    .lab = ifelse(.show, label_fun(.data[[value]]), ""))
  p <- ggplot(d, aes(.data[[x]], .data[[y]], fill = .fill)) + geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = .lab, colour = abs(.fill) > (if (signed) 0.45 else 0.6 * max(abs(.fill), na.rm = TRUE))), size = label_size,
              show.legend = FALSE) +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), na.value = "grey15") +
    labs(title = title, subtitle = subtitle, caption = caption, x = NULL, y = NULL) + th +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_text(angle = 30, hjust = 1),
          legend.title = element_text(size = 7.5), legend.text = element_text(size = 7))
  if (x == "period") p <- p + x_periods() + theme(axis.text.x = element_text(angle = 0, hjust = 0.5, lineheight = 0.9))
  bar <- guide_colourbar(title.position = "top", barwidth = unit(6, "cm"), barheight = unit(0.25, "cm"))
  if (signed) p + scale_fill_gradient2(low = NEG, mid = "#F7F7F7", high = POS, midpoint = 0, limits = c(-1, 1),
                                       na.value = "grey92", name = "Mean valence", guide = bar)
  else p + scale_fill_gradient(low = HEAT_LO, high = HEAT_HI, na.value = "grey92", labels = pct, name = legend,
                               limits = c(0, NA), n.breaks = 5, guide = bar)
}

# midpoint of stacked bar to place labels
mid_stack <- function(d, bar, seg, value)                         # centre of each segment, first level on the left
  d %>% arrange(.data[[bar]], .data[[seg]]) %>% group_by(.data[[bar]]) %>%
  mutate(.mid = cumsum(.data[[value]]) - .data[[value]] / 2) %>% ungroup()

# prevent label overlaps
spread_labels <- function(y, gap) {                                # end-of-line labels at least `gap` apart, order kept
  o <- order(y); s <- y[o]
  for (i in seq_along(s)[-1]) s[i] <- max(s[i], s[i - 1] + gap)
  s <- s - (mean(s) - mean(y[o])) * 0.5                            # recentre part-way so the stack doesn't drift up
  for (i in seq_along(s)[-1]) s[i] <- max(s[i], s[i - 1] + gap)
  out <- y; out[o] <- s; out
}

# labels at the end of time series charts for each series

end_lines <- function(d, title, file, w, h, what, caption, subtitle = NULL) {   # topic shares over periods, labelled at the end
  d <- d %>% mutate(period = droplevels(factor(period, PERIOD_ORDER)))        # positions = the periods shown
  last <- d %>% group_by(topic_label) %>% filter(as.integer(period) == max(as.integer(period))) %>% ungroup()
  top <- max(d$est) * 1.08
  last$ly <- spread_labels(last$est, gap = top * 0.045)
  nper <- nlevels(droplevels(d$period))
  p <- ggplot(d, aes(period, est, group = topic_label, colour = topic)) +
    geom_line(linewidth = 0.7) + geom_point(size = 1.4) +
    geom_segment(data = last, aes(x = as.integer(period) + 0.05, xend = as.integer(period) + 0.22, y = est, yend = ly),
                 linewidth = 0.25) +
    geom_text(data = last, aes(x = as.integer(period) + 0.25, y = ly, label = topic_label), hjust = 0, size = 2.6) +
    x_periods(expand = expansion(add = c(0.3, 0.6 + 0.35 * nper))) +
    scale_y_continuous(labels = pct, expand = c(0, 0)) +
    scale_colour_manual(values = TOPIC_COL, guide = "none") + coord_cartesian(ylim = c(0, top), clip = "off") +
    labs(title = title, subtitle = subtitle, x = NULL, y = "Share of texts about AI", caption = caption) + th
  save_fig(p, file, w, h, what)
}

wrap_cap <- function(s, width = 150) paste(strwrap(s, width), collapse = "\n")
cap_cat <- function(extra = "", ci = TRUE, width = 150)
  wrap_cap(paste0(if (ci) CI_NOTE else PT_NOTE, " Sample: ", format(n_cat, big.mark = ","), " texts about AI.", extra, SRC_NOTE), width)
cap_foc <- function(extra = "", ci = TRUE, width = 150)
  wrap_cap(paste0(if (ci) CI_NOTE else PT_NOTE, " Sample (focal subreddits): ", format(n_foc, big.mark = ","), " texts about AI.", extra, SRC_NOTE), width)
grey_note <- sprintf(" Grey: fewer than %d texts.", MIN_N)

# proposed new topics

newt <- x %>% filter(ai, !is.na(proposed_new_topic)) %>% mutate(t = tolower(trimws(proposed_new_topic))) %>%
  group_by(proposed_new_topic = t) %>% summarise(texts = n(), weighted = sum(w, na.rm = TRUE), .groups = "drop") %>%
  arrange(desc(texts))
save_tbl(newt, "proposed_new_topics", "Proposed new topics (texts about AI that fit no topic), all of the run, by count")
p <- ggplot(head(newt, 10) %>% mutate(proposed_new_topic = factor(proposed_new_topic, rev(proposed_new_topic))), aes(texts, proposed_new_topic)) +
  geom_col(fill = "#BDBDBD", width = 0.7) +
  geom_text(aes(label = scales::comma(texts)), hjust = -0.15, size = 2.5, colour = "grey20") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.12)), labels = scales::comma) +
  labs(title = "Ten most frequent proposed new topics", subtitle = sprintf("Topics the LLM proposed for the %s texts about AI that fit no codebook topic (whole run, unweighted)",
                                                                           format(sum(!is.na(x$proposed_new_topic) & x$ai), big.mark = ",")),
       x = "Texts", y = NULL, caption = wrap_cap(paste0("Counts of texts in the sample.", SRC_NOTE), 110)) + th
save_fig(p, "09_proposed_new_topics", 6, 3.4, "Top 10 proposed new topics")

### Graphs

## 1. Topics

# overall topic prevalence

# prevalence by topic, all communities and outside AI communities - top 10
tcols <- paste0("t_", topic_codes)
t_all <- scoped(tcols) %>% lab_topics()
save_tbl(t_all %>% select(scope, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_overall",
         "Share of texts about AI with each topic, all communities and outside AI communities")
ord <- t_all %>% filter(scope == "All communities") %>% arrange(est) %>% pull(topic_label)
topics_dots <- function(d, title, file, h, what) {
  p <- ggplot(d %>% mutate(topic_label = factor(topic_label, intersect(ord, topic_label))), aes(est, topic_label, colour = scope)) +
    geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.3, linewidth = 0.4, position = position_dodge(width = 0.6)) +
    geom_point(size = 1.6, position = position_dodge(width = 0.6)) +
    scale_colour_manual(values = SCOPE_COL, name = NULL) +
    scale_x_continuous(labels = pct, limits = c(0, ceil_to(d$hi, 0.05)), expand = c(0, 0)) +
    labs(title = title, subtitle = "Share of texts about AI with each topic (topics from LLM classification; a text can have several)",
         x = "Share of texts about AI", y = NULL, caption = cap_cat(width = 120)) + th
  save_fig(p, file, 7.2, h, what)
}
topics_dots(t_all, "Topics of texts about AI", "01_topics_overall", 6, "Topic prevalence, all communities vs outside AI communities")
topics_dots(filter(t_all, topic_label %in% tail(ord, 10)), "The ten most common topics of texts about AI", "01b_topics_top10", 3.8,
            "Topic prevalence, ten most common topics, all communities vs outside AI communities")

# topics by period heatmap, all communities

t_per <- scoped(tcols, "period") %>% lab_topics() %>% order_periods()
save_tbl(t_per %>% select(scope, period, topic, topic_label, topic_group, est, se, lo, hi, n) %>% arrange(scope, topic, period),
         "topics_by_period", "Topic prevalence by period, all communities and outside AI communities")
p <- heat(filter(t_per, scope == "All communities") %>% mutate(topic_label = factor(topic_label, ord)), "period", "topic_label",
          "Topics of texts about AI by period, all communities", "Share of texts about AI with each topic (%; topics from LLM classification)",
          cap_cat(grey_note, ci = FALSE, width = 110), label_fun = dp(2), label_size = 2.3)
save_fig(p, "02_topics_by_period_heatmap", 6.2, 7, "Topic x period heatmap, all communities")
top8 <- head(rev(ord), 8)
end_lines(filter(t_per, scope == "All communities", topic_label %in% top8), "The eight most common topics over time, all communities",
          subtitle = "Share of texts about AI with each topic (topics from LLM classification)",
          "03_topics_by_period_lines", 7.2, 4.4, "Top 8 topics over time, all communities",
          cap_cat(" Colours follow topic groups (yellow: work and the economy; pink: using AI; orange: AI content; wine: the AI industry; blue: politics, law and society).",
                  ci = FALSE, width = 140))

# topics by community type -

frac <- cat_t %>% filter(ai) %>% select(id, w, broad, all_of(tcols)) %>%
  mutate(k = rowSums(across(all_of(tcols)))) %>% filter(k > 0) %>%
  pivot_longer(all_of(tcols), names_to = "topic", values_to = "has") %>% filter(has == 1) %>%
  mutate(topic = sub("^t_", "", topic), topic_group = unname(topic_group[topic]), share = w / k)
comp <- bind_rows(frac %>% mutate(broad = "All communities"), frac) %>% group_by(broad, topic_group) %>%
  summarise(s = sum(share), .groups = "drop") %>% group_by(broad) %>% mutate(share = s / sum(s)) %>% ungroup() %>%
  mutate(broad = factor(broad, c("All communities", BROAD_ORDER)))
save_tbl(comp %>% select(broad, topic_group, share), "topic_group_composition_by_broad",
         "Composition of AI talk by topic group (each text's weight split equally among its topics; adds to 100%)")
comp <- comp %>% mutate(topic_group = factor(topic_group, names(GROUP_COL)))
p <- ggplot(comp, aes(share, rev_f(broad), fill = topic_group)) + geom_col(width = 0.7, position = position_stack(reverse = TRUE)) +
  geom_text(data = mid_stack(comp, "broad", "topic_group", "share") %>% filter(share >= 0.05),
            aes(x = .mid, label = pct(share), colour = topic_group %in% c("Work and the economy", "Using AI")), size = 2.4, show.legend = FALSE) +
  scale_colour_manual(values = c(`TRUE` = "grey15", `FALSE` = "white"), guide = "none") +
  scale_x_continuous(labels = pct, expand = c(0, 0)) +
  scale_fill_manual(values = GROUP_COL, name = NULL) +
  guides(fill = guide_legend(nrow = 2)) +
  labs(title = "What AI talk is about, by community type", subtitle = "Topic groups (topics from LLM classification), normalised to 100% (multi-topic texts split equally)",
       x = NULL, y = NULL, caption = cap_cat(ci = FALSE)) + th
save_fig(p, "08_topic_groups_by_broad_category", 7.2, 3.8, "Normalised composition by topic group and broad category (stacked)")

# topics by broad category heatmap

t_br <- west(cat_t, tcols, "broad", domain = ai_c) %>% lab_topics() %>% mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(t_br %>% select(broad, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_broad_category", "Topic prevalence by broad category")
p <- heat(t_br %>% mutate(topic_label = factor(topic_label, ord)), "broad", "topic_label", "Topics of texts about AI by broad category",
          "Share of texts about AI with each topic (%; topics from LLM classification)", cap_cat(grey_note, ci = FALSE, width = 120), label_fun = dp(2), label_size = 2.1)
save_fig(p, "04_topics_by_broad_category", 7, 7, "Topic x broad category heatmap")
t_ca <- west(cat_t, tcols, "category", domain = ai_c) %>% lab_topics() %>% mutate(category = factor(category, CATEGORY_ORDER))
save_tbl(t_ca %>% select(category, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_category", "Topic prevalence by detailed category")
p <- heat(t_ca %>% mutate(topic_label = factor(topic_label, ord)), "category", "topic_label", "Topics of texts about AI by category",
          "Share of texts about AI with each topic (%; topics from LLM classification)", cap_cat(grey_note, ci = FALSE, width = 130), label_fun = dp(1), label_size = 2.2)
save_fig(p, "05_topics_by_category", 7.2, 7, "Topic x detailed category heatmap")

# topics of text about AI by focal subreddit

t_fo <- west(foc, tcols, "focal_sub", domain = ai_f) %>% filter(!is.na(focal_sub)) %>% rename(subreddit = focal_sub) %>% lab_topics()
sub_ord <- foc %>% filter(!is.na(focal_sub)) %>% distinct(subreddit, category) %>% mutate(category = factor(category, CATEGORY_ORDER)) %>% arrange(category, subreddit) %>% pull(subreddit)
save_tbl(t_fo %>% select(subreddit, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_focal_subreddit", "Topic prevalence by focal subreddit")
p <- heat(t_fo %>% mutate(topic_label = factor(topic_label, ord), subreddit = factor(paste0("r/", subreddit), paste0("r/", sub_ord))),
          "subreddit", "topic_label", "Topics of texts about AI by focal subreddit", "Share of texts about AI with each topic (%; topics from LLM classification)",
          cap_foc(grey_note, ci = FALSE, width = 130), label_fun = dp(1), label_size = 1.9)
save_fig(p, "06_topics_by_focal_subreddit", 7.2, 7.2, "Topic x focal subreddit heatmap (subreddits ordered by category)")


# topic prevalence by period in r/antiai, r/accelerate, r/technology (3 case studies)

t_cs <- west(foc, tcols, c("focal_sub", "period"), domain = foc$ai & foc$subreddit %in% CASE_STUDIES) %>%
  filter(focal_sub %in% CASE_STUDIES) %>% rename(subreddit = focal_sub) %>% lab_topics() %>% order_periods()
save_tbl(t_cs %>% select(subreddit, period, topic, topic_label, est, se, lo, hi, n) %>% arrange(subreddit, topic, period),
         "topics_case_studies_by_period", "Topic prevalence by period in r/antiai, r/accelerate and r/technology")


# heatmap - topics over time in three case study communities

p <- heat(t_cs %>% mutate(topic_label = factor(topic_label, ord), subreddit = factor(paste0("r/", subreddit), paste0("r/", CASE_STUDIES))),
          "period", "topic_label", "Topics over time in the three case-study communities", "Share of texts about AI with each topic (%; topics from LLM classification)",
          cap_foc(paste0(grey_note, " Each community from its first period (r/antiai from March 2025, r/accelerate from January 2025)."),
                  ci = FALSE, width = 130), label_fun = dp(1), label_size = 2.1) +
  facet_grid(~ subreddit, scales = "free_x", space = "free_x")
save_fig(p, "07_topics_case_studies", 7.2, 7, "Topic x period heatmaps for r/antiai, r/accelerate, r/technology")
for (i in seq_along(CASE_STUDIES)) {                              # top 5 topics in each community, over time
  s <- CASE_STUDIES[i]
  top5 <- t_fo %>% filter(subreddit == s) %>% slice_max(est, n = 5, with_ties = FALSE) %>% pull(topic)
  end_lines(t_cs %>% filter(subreddit == s, topic %in% top5, n >= MIN_N), sprintf("The five most common topics in r/%s over time", s),
            subtitle = "Share of texts about AI with each topic (topics from LLM classification)",
            sprintf("07%s_topics_%s_lines", letters[i + 1], s), 6, 3.8, sprintf("Top 5 topics over time in r/%s", s),
            cap_foc(sprintf(" Five most common topics in r/%s over the whole series; periods with %d+ texts.", s, MIN_N), ci = FALSE, width = 120))
}

## 2. valence and arousal

# arousal and valence by period (table)

va_cols <- c("arousal", "text_valence", "valence_ai_technology")
VA_LABEL <- c(arousal = "Arousal (0-100)", text_valence = "Valence, mean over targets", valence_ai_technology = "Valence toward AI technology",
              valence_ai_companies = "Valence toward AI companies")

# Weighted distributions of valence toward AI technology and of arousal, 2026

d26 <- cat_t %>% filter(ai, period == "2026 (Jan-Oct)")
hist_w <- function(v, w, breaks) { h <- tapply(w, cut(v, breaks, include.lowest = TRUE), sum); h[is.na(h)] <- 0
tibble(bin = names(h), share = as.numeric(h) / sum(w[!is.na(v)])) }
hv <- hist_w(d26$valence_ai_technology, d26$w, seq(-1, 1, 0.1)) %>% mutate(mid = seq(-0.95, 0.95, 0.1), measure = VA_LABEL["valence_ai_technology"])
ha <- hist_w(d26$arousal, d26$w, seq(0, 100, 5)) %>% mutate(mid = seq(2.5, 97.5, 5), measure = VA_LABEL["arousal"])
save_tbl(bind_rows(hv, ha) %>% select(measure, bin, mid, share), "distributions_2026", "Weighted distributions, 2026: valence toward AI technology (bins of 0.1) and arousal (bins of 5)")
aro_ramp <- grDevices::colorRampPalette(c("#DADAEB", "#3F007D"))(20)          # arousal: light (calm) to dark (heated)
hd <- bind_rows(hv %>% mutate(half = 0.045, fill = BAND_COL[band_of(mid)]),
                ha %>% mutate(half = 2.25, fill = aro_ramp[findInterval(mid, seq(0, 100, 5))])) %>%
  mutate(measure = factor(measure, VA_LABEL[c("arousal", "valence_ai_technology")]))
p <- ggplot(hd) + geom_rect(aes(xmin = mid - half, xmax = mid + half, ymin = 0, ymax = share, fill = fill)) +
  geom_blank(data = tibble(measure = factor(VA_LABEL[c("arousal", "arousal", "valence_ai_technology", "valence_ai_technology")], levels(hd$measure)),
                           x = c(0, 100, -1, 1)), aes(x = x)) +
  facet_wrap(~ measure, scales = "free_x") + scale_fill_identity() +
  scale_x_continuous(expand = c(0, 0)) + scale_y_continuous(labels = pct, expand = expansion(mult = c(0, 0.05))) +
  labs(title = "Distribution of arousal and valence, all sampled subreddits, Jan-Oct 2026",
       subtitle = "Arousal shaded light (calm) to dark (heated); valence in its five bands, red negative to blue positive",
       x = NULL, y = "Share of texts",
       caption = cap_cat(sprintf(" 2026 (Jan-Oct): %s texts about AI; valence toward AI technology: %s texts.",
                                 format(nrow(d26), big.mark = ","), format(sum(!is.na(d26$valence_ai_technology)), big.mark = ",")),
                         ci = FALSE, width = 140)) + th + theme(panel.spacing = unit(18, "pt"))
save_fig(p, "16_distributions_2026", 7.2, 3.4, "Weighted distributions of valence toward AI technology and of arousal, 2026")

va_per <- scoped(va_cols, "period") %>% order_periods()
save_tbl(va_per %>% select(scope, period, measure, est, se, lo, hi, n), "valence_arousal_by_period", "Arousal and valence by period")


# Fixed axes per measure (facets with free scales get these limits through geom_blank): arousal from 0, valence to 0
va_limits <- function(d, measures, aro = c(0, 50), val = c(-0.5, 0)) {
  a <- d[d$measure_code == "arousal", ]; v <- d[d$measure_code != "arousal", ]     # one valence axis for every valence panel
  a_lim <- c(aro[1], max(aro[2], if (nrow(a)) ceil_to(a$hi, 10) else aro[2]))
  v_lim <- c(min(val[1], if (nrow(v)) -ceil_to(-v$lo, 0.25) else val[1]), max(val[2], if (nrow(v)) ceil_to(v$hi, 0.25) else val[2]))
  bind_rows(lapply(measures, function(m) tibble(measure_code = m, y = if (m == "arousal") a_lim else v_lim))) %>%
    mutate(measure = factor(VA_LABEL[measure_code], VA_LABEL))
}
zero_lines <- function(measures) data.frame(measure = factor(VA_LABEL[setdiff(measures, "arousal")], VA_LABEL), y = 0)

# Arousal and valence towards AI technology by period

va_time <- function(d, colour_col, colours, measures, ncol, title, file, w, h, what, caption, aro, val, col_labels = waiver()) {
  d <- d %>% mutate(measure_code = measure, measure = factor(VA_LABEL[measure], VA_LABEL))
  dodge <- position_dodge(0.35)
  p <- ggplot(d, aes(period, est, colour = .data[[colour_col]], group = .data[[colour_col]])) +
    geom_blank(data = va_limits(d, measures, aro, val), aes(x = NULL, y = y, colour = NULL, group = NULL)) +
    geom_hline(data = zero_lines(measures), aes(yintercept = y), colour = "grey55", linewidth = 0.3) +
    geom_line(position = dodge, linewidth = 0.6) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.25, linewidth = 0.4, position = dodge) +
    geom_point(size = 1.5, position = dodge) +
    facet_wrap(~ measure, scales = "free_y", ncol = ncol) + x_periods() + coord_cartesian(clip = "off") +
    scale_y_continuous(expand = c(0, 0)) + scale_colour_manual(values = colours, labels = col_labels, name = NULL) +
    labs(title = title, x = NULL, y = NULL, caption = caption) + th +
    theme(axis.text.x = element_text(size = 6.5, lineheight = 0.9), panel.spacing = unit(14, "pt"))
  save_fig(p, file, w, h, what)
}
va_time(va_per, "scope", SCOPE_COL, va_cols, 3, "Arousal and valence of texts about AI over time", "10_valence_arousal_by_period",
        8.2, 3.6, "Arousal, mean valence and valence toward AI technology by period", cap_cat(), aro = c(0, 50), val = c(-0.5, 0))

#Valence toward AI technology over time; Valence toward AI technology by community type

bcols <- paste0("b_", gsub(" ", "_", BANDS))
band_tbl <- function(by) west(cat_t, bcols, by, domain = ai_c & !is.na(cat_t$band_ai)) %>%
  mutate(band = factor(gsub("_", " ", sub("^b_", "", measure)), BANDS))
bp <- band_tbl("period") %>% order_periods()
bb <- band_tbl("broad") %>% mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(bind_rows(bp %>% mutate(by = "period", group = as.character(period)), bb %>% mutate(by = "broad category", group = as.character(broad))) %>%
           select(by, group, band, est, se, lo, hi, n), "valence_ai_technology_bands",
         "Valence toward AI technology in five bands, by period and by broad category")
band_plot <- function(d, ycol, title, file, what) {
  st <- position_stack(reverse = TRUE)                              # very negative on the left
  p <- ggplot(d, aes(est, rev_f(.data[[ycol]]), fill = band)) + geom_col(width = 0.7, position = st) +
    geom_text(data = mid_stack(d, ycol, "band", "est") %>% filter(est >= 0.04),
              aes(x = .mid, label = pct(est), colour = band %in% c("very negative", "very positive")), size = 2.4, show.legend = FALSE) +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), guide = "none") +
    scale_fill_manual(values = BAND_COL, name = NULL, labels = BAND_KEY) +
    scale_x_continuous(labels = pct, limits = c(0, 1.0001), expand = c(0, 0)) + coord_cartesian(clip = "off") +
    guides(fill = guide_legend(nrow = 1)) +
    labs(title = title, subtitle = "Texts that evaluate AI technology, by valence band",
         x = NULL, y = NULL, caption = cap_cat(ci = FALSE)) + th + theme(plot.margin = margin(6, 22, 6, 6))
  save_fig(p, file, 7.2, if (ycol == "broad") 3.8 else 3.4, what)
}
band_plot(bp, "period", "Valence toward AI technology over time", "17_valence_ai_technology_by_period", "Valence toward AI technology in five bands by period")
band_plot(bb, "broad", "Valence toward AI technology by community type", "18_valence_ai_technology_by_broad", "Valence toward AI technology in five bands by broad category")

# scatterplot - Valence toward AI technology and arousal of texts

scatter_va <- function(d, xcol, title, file, what, caption, label_prefix = "", lims) {
  d$side <- sign_col(d[[paste0(xcol, "_lo")]], d[[paste0(xcol, "_hi")]])
  p <- ggplot(d, aes(.data[[xcol]], arousal)) +
    geom_vline(xintercept = 0, colour = "grey55", linewidth = 0.3) +
    geom_errorbar(aes(ymin = arousal_lo, ymax = arousal_hi, colour = side), width = 0.012 * diff(lims$x), linewidth = 0.35) +
    geom_errorbar(aes(xmin = .data[[paste0(xcol, "_lo")]], xmax = .data[[paste0(xcol, "_hi")]], colour = side),
                  width = 0.012 * diff(lims$y), orientation = "y", linewidth = 0.35) +
    geom_point(aes(colour = side), size = 1.8) +
    scale_colour_manual(values = SIGN_COL, name = "Valence") +
    (if (requireNamespace("ggrepel", quietly = TRUE))
      ggrepel::geom_text_repel(aes(label = paste0(label_prefix, unit)), size = 2.5, min.segment.length = 0, seed = 1,
                               max.overlaps = Inf, box.padding = 0.4, point.padding = 0.3, force = 2,
                               segment.colour = "grey60", segment.size = 0.2)
     else geom_text(aes(label = paste0(label_prefix, unit)), size = 2.5, hjust = -0.15, vjust = -0.6)) +
    scale_x_continuous(expand = c(0, 0)) + scale_y_continuous(expand = c(0, 0)) + coord_cartesian(xlim = lims$x, ylim = lims$y, clip = "off") +
    labs(title = title, x = VA_LABEL[xcol], y = "Arousal (0-100)", caption = caption) + th + theme(legend.position = "right", plot.margin = margin(10, 14, 6, 6))
  save_fig(p, file, 7.2, 5.2, what)
}
wide_va <- function(d, unit_col, ys = c("arousal", "text_valence", "valence_ai_technology"), dom) {
  west(d, ys, unit_col, domain = dom) %>% rename(unit = all_of(unit_col)) %>%
    select(unit, measure, est, lo, hi, n) %>%
    pivot_wider(names_from = measure, values_from = c(est, lo, hi, n), names_glue = "{measure}_{.value}") %>%
    rename_with(~ sub("_est$", "", .x)) %>% mutate(n = arousal_n)
}
ZOOM <- " Axes zoomed to the data and shared by the six scatterplots (arousal does not start at 0)."
levels_va <- list(list("broad", cat_t, ai_c, "broad categories", "12", cap_cat(ZOOM, width = 120), ""),
                  list("category", cat_t, ai_c, "categories", "13", cap_cat(ZOOM, width = 120), ""),
                  list("focal_sub", foc, ai_f, "focal subreddits", "14", cap_foc(ZOOM, width = 120), "r/"))
wides <- lapply(levels_va, function(lv) wide_va(lv[[2]], lv[[1]], dom = lv[[3]]) %>% filter(!is.na(unit), n >= MIN_N))
allw <- bind_rows(wides)                                          # one set of axes for all six scatterplots
# Axes zoomed to the data (with room for labels), shared by all six so they compare; valence always shows 0
v_all <- c(allw$text_valence_lo, allw$text_valence_hi, allw$valence_ai_technology_lo, allw$valence_ai_technology_hi)
sc_lims <- list(x = c(min(0, floor((min(v_all, na.rm = TRUE) - 0.05) * 10) / 10), max(0, ceiling((max(v_all, na.rm = TRUE) + 0.05) * 10) / 10)),
                y = c(5 * floor((min(allw$arousal_lo, na.rm = TRUE) - 2) / 5), 5 * ceiling((max(allw$arousal_hi, na.rm = TRUE) + 2) / 5)))
for (k in seq_along(levels_va)) {
  lv <- levels_va[[k]]; w <- wides[[k]]
  save_tbl(w %>% rename(!!(if (lv[[1]] == "focal_sub") "subreddit" else lv[[1]]) := unit),
           paste0("valence_arousal_by_", if (lv[[1]] == "focal_sub") "focal_subreddit" else lv[[1]]),
           paste("Mean valence (over targets and toward AI technology) and arousal by", lv[[4]]))
  fn <- if (lv[[1]] == "focal_sub") "subreddit" else lv[[1]]
  scatter_va(w, "text_valence", paste("Valence and arousal by", lv[[4]]), paste0(lv[[5]], "a_valence_arousal_", fn),
             paste("Valence (mean over targets) vs arousal by", lv[[4]]), lv[[6]], lv[[7]], sc_lims)
  scatter_va(w, "valence_ai_technology", paste("Valence toward AI technology and arousal by", lv[[4]]),
             paste0(lv[[5]], "b_valence_ai_technology_arousal_", fn), paste("Valence toward AI technology vs arousal by", lv[[4]]), lv[[6]], lv[[7]],
             sc_lims)
}

# Valence and arousal by target, 2026

vt <- bind_rows(lapply(target_codes, function(tc) {
  dom <- ai_c & y26 & !is.na(cat_t[[paste0("v_", tc)]])
  v <- west(cat_t, paste0("v_", tc), domain = dom) %>% mutate(measure = "valence toward the target")
  a <- west(cat_t, "arousal", domain = dom) %>% mutate(measure = "arousal of texts evaluating it")
  s <- west(cat_t, paste0("has_", tc), domain = ai_c & y26) %>% mutate(measure = "share of texts about AI evaluating it")
  bind_rows(v, a, s) %>% mutate(target = tc)
}))
save_tbl(vt %>% mutate(target_label = target_label(target)) %>% select(target, target_label, measure, est, se, lo, hi, n),
         "valence_arousal_by_target_2026", "Valence toward each target, arousal of texts evaluating it, and share evaluating it, 2026")


# Valence and arousal by target, 2026


# scatterplot - valence towards target and arousal of texts
# Valence (-1 to 1, coloured by side of 0) beside arousal (0-100), one row per unit labelled with its n
va_dots <- function(d, label_col, title, subtitle, file, h, what, caption, val_name, aro_name) {
  d <- d %>% mutate(colour = ifelse(measure == "v", sign_col(lo, hi), "arousal"),
                    measure = factor(ifelse(measure == "v", val_name, aro_name), c(val_name, aro_name)))
  lims <- tibble(measure = factor(c(val_name, val_name, aro_name, aro_name), c(val_name, aro_name)), x = c(-1, 1, 0, 100),
                 lab = d[[label_col]][1])
  p <- ggplot(d, aes(est, .data[[label_col]], colour = colour)) +
    geom_blank(data = lims, aes(x = x, y = lab, colour = NULL)) +
    geom_vline(data = data.frame(measure = factor(val_name, levels(d$measure)), x = 0), aes(xintercept = x), colour = "grey55", linewidth = 0.3) +
    geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.35, linewidth = 0.4) + geom_point(size = 1.6) +
    facet_wrap(~ measure, scales = "free_x") + scale_x_continuous(expand = c(0, 0)) +
    scale_colour_manual(values = c(SIGN_COL, arousal = ARO), breaks = names(SIGN_COL), name = "Valence", drop = FALSE) +
    labs(title = title, subtitle = subtitle, x = NULL, y = NULL, caption = caption) + th +
    theme(panel.spacing = unit(16, "pt"))
  save_fig(p, file, 7.2, h, what)
}
vt_ord <- vt %>% filter(measure == "valence toward the target") %>% arrange(est) %>% pull(target)
vt_n <- vt %>% filter(measure == "valence toward the target") %>% select(target, n_eval = n)
vtp <- vt %>% filter(measure != "share of texts about AI evaluating it") %>% left_join(vt_n, by = "target") %>%
  filter(n_eval >= MIN_N) %>%
  mutate(label = sprintf("%s (n = %s)", target_label(target), format(n_eval, big.mark = ",", trim = TRUE)),
         label = factor(label, unique(label[order(match(target, vt_ord))])),
         measure = ifelse(measure == "valence toward the target", "v", "a"))
va_dots(vtp, "label", "Who is evaluated, how, and how heatedly (2026)",
        sprintf("Targets with %d+ texts; n = texts evaluating the target", MIN_N), "11_valence_arousal_by_target_2026", 4.6,
        "Valence toward each target and arousal of texts evaluating it, 2026", cap_cat(" 2026 (Jan-Oct) only.", width = 130),
        "Valence toward the target", "Arousal of texts evaluating it (0-100)")

# Arousal, valence, valence toward AI technology and AI companies over time, three case studies

va_cs <- west(foc, c("arousal", "text_valence", "valence_ai_technology", "valence_ai_companies"), c("focal_sub", "period"),
              domain = foc$ai & foc$subreddit %in% CASE_STUDIES) %>% filter(focal_sub %in% CASE_STUDIES) %>% rename(subreddit = focal_sub) %>%
  order_periods()
save_tbl(va_cs %>% select(subreddit, period, measure, est, se, lo, hi, n) %>% arrange(subreddit, measure, period),
         "valence_arousal_case_studies_by_period", "Arousal and valence (overall, toward AI technology, toward AI companies) by period, three case studies")
va_time(va_cs %>% filter(n >= MIN_N) %>% mutate(subreddit = factor(subreddit, CASE_STUDIES)), "subreddit", CASE_COL,
        c("arousal", "text_valence", "valence_ai_technology", "valence_ai_companies"), 2,
        "Valence and arousal over time in the three case-study communities", "15_valence_arousal_case_studies", 7.2, 5.6,
        "Arousal, valence, valence toward AI technology and AI companies over time, three case studies",
        cap_foc(sprintf(" Periods with %d+ texts.", MIN_N)), aro = c(0, 50), val = c(-1, 0.5), col_labels = function(v) paste0("r/", v))

## 3. discrete emotions


# Discrete emotions in texts about AI
ecols <- paste0("e_", emotion_codes)
lab_e <- function(d) d %>% mutate(emotion = sub("^e_", "", measure), emotion_label = factor(EMO_LABEL[emotion], EMO_LABEL))
e_all <- scoped(ecols) %>% lab_e()
save_tbl(e_all %>% filter(scope == "All communities") %>% select(emotion, emotion_label, est, se, lo, hi, n), "emotions_overall",
         "Discrete emotions (and none) as shares of texts about AI, all communities (adds to 100%)")
save_tbl(e_all %>% select(scope, emotion, emotion_label, est, se, lo, hi, n), "emotions_overall_by_scope", "Discrete emotions, all communities and outside AI communities")
p <- ggplot(e_all, aes(est, rev_f(emotion_label), colour = scope)) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.3, linewidth = 0.4, position = position_dodge(width = 0.6)) +
  geom_point(size = 1.6, position = position_dodge(width = 0.6)) +
  scale_colour_manual(values = SCOPE_COL, name = NULL) + scale_x_continuous(labels = pct, limits = c(0, ceil_to(e_all$hi, 0.1)), expand = c(0, 0)) +
  labs(title = "Discrete emotions in texts about AI", subtitle = "Share of texts about AI; one dominant emotion per text, or none",
       x = NULL, y = NULL, caption = cap_cat()) + th
save_fig(p, "19_emotions_overall", 6.4, 4, "Distribution of discrete emotions, all communities vs outside AI communities")

# Emotion x period heatmap

e_per <- west(cat_t, ecols, "period", domain = ai_c) %>% lab_e() %>% order_periods()
save_tbl(e_per %>% select(period, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_period", "Discrete emotions by period, all communities")
p <- heat(e_per, "period", "emotion_label", "Discrete emotions over time, all communities", "Share of texts about AI (%)",
          cap_cat(grey_note, ci = FALSE, width = 105), label_fun = dp(2)) +
  scale_y_discrete(limits = rev)
save_fig(p, "20_emotions_by_period", 6, 4.6, "Emotion x period heatmap")
e_br <- west(cat_t, ecols, "broad", domain = ai_c & y26) %>% lab_e() %>% mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(e_br %>% select(broad, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_broad_2026", "Discrete emotions by broad category, 2026")


# Emotions directed at each target, 2026

p <- heat(e_br, "broad", "emotion_label", "Discrete emotions by community type, 2026", "Share of texts about AI (%)",
          cap_cat(paste0(" 2026 (Jan-Oct) only.", grey_note), ci = FALSE, width = 115), label_fun = dp(2), label_size = 2.2) +
  scale_y_discrete(limits = rev)
save_fig(p, "21_emotions_by_broad_2026", 6.6, 4.6, "Emotion x broad category heatmap, 2026")
emo_cols <- setdiff(ecols, "e_none")
e_tg <- bind_rows(lapply(target_codes, function(tc) {
  dom <- ai_c & y26 & cat_t[[paste0("et_", tc)]] %in% 1
  west(cat_t, emo_cols, domain = dom) %>% mutate(target = tc)
})) %>% lab_e() %>% mutate(target_label = target_label(target))
save_tbl(e_tg %>% select(target, target_label, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_target_2026",
         "Emotions directed at each target, 2026: of the texts whose emotion is aimed at the target, the share with each emotion")
tg_keep <- e_tg %>% group_by(target) %>% summarise(n = first(n)) %>% filter(n >= MIN_N) %>% pull(target)
p <- heat(e_tg %>% filter(target %in% tg_keep), "emotion_label", "target_label", "Which emotions are aimed at whom (2026)",
          "Of texts whose emotion is aimed at the target, share with each emotion (%; rows add to 100)",
          cap_cat(paste0(" 2026 (Jan-Oct) only.", grey_note), ci = FALSE, width = 130),
          legend = "Share of texts aimed at the target", label_fun = dp(2), label_size = 2.1)
save_fig(p, "22_emotions_by_target_2026", 7.4, 2.4 + 0.3 * length(tg_keep), "Target x emotion heatmap, 2026 (rows: emotion targets)")

# 4. topics and affect

# scatter - Valence toward AI technology and arousal by topic
ta <- bind_rows(lapply(topic_codes, function(tc) {
  dom <- ai_c & cat_t[[paste0("t_", tc)]] %in% 1
  west(cat_t, c("arousal", "text_valence", "valence_ai_technology", ecols), domain = dom) %>% mutate(topic = tc)
})) %>% mutate(topic_label = unname(topic_label[topic]))
save_tbl(ta %>% select(topic, topic_label, measure, est, se, lo, hi, n), "topics_affect",
         "By topic: mean arousal, mean valence, valence toward AI technology, and each emotion's share")
dom_e <- ta %>% filter(grepl("^e_", measure), measure != "e_none") %>% group_by(topic, topic_label) %>% slice_max(est, n = 1, with_ties = FALSE) %>%
  transmute(dominant_emotion = sub("^e_", "", measure), dominant_share = est) %>%
  left_join(ta %>% filter(measure == "e_none") %>% transmute(topic, share_none = est), by = "topic")
save_tbl(dom_e %>% ungroup(), "topics_dominant_emotion", "Dominant discrete emotion by topic (excluding none), with the share coded none")
tav <- ta %>% filter(measure %in% c("arousal", "valence_ai_technology"), n >= MIN_N)
ta_n <- tav %>% filter(measure == "arousal") %>% select(topic, n_topic = n)
ta_ord <- tav %>% filter(measure == "valence_ai_technology") %>% arrange(est) %>% pull(topic)
tav <- tav %>% inner_join(ta_n, by = "topic") %>% filter(topic %in% ta_ord) %>%
  mutate(label = sprintf("%s (n = %s)", topic_label, format(n_topic, big.mark = ",", trim = TRUE)),
         label = factor(label, unique(label[order(match(topic, ta_ord))])), measure = ifelse(measure == "arousal", "a", "v"))
va_dots(tav, "label", "Valence toward AI technology and arousal by topic",
        sprintf("Topics (from LLM classification) with %d+ texts; n = texts about AI with the topic", MIN_N), "23_topics_valence_arousal", 6.4,
        "Valence toward AI technology and arousal by topic", cap_cat(width = 130),
        VA_LABEL[["valence_ai_technology"]], "Arousal (0-100)")
te <- ta %>% filter(grepl("^e_", measure)) %>% lab_e()
p <- heat(te %>% mutate(topic_label = factor(topic_label, ord)), "emotion_label", "topic_label", "Emotions by topic",
          "Share of texts about AI with the topic (%; rows add to 100 with none; topics and emotions from LLM classification)", cap_cat(grey_note, ci = FALSE, width = 130),
          legend = "Share of the topic's texts", label_fun = dp(1), label_size = 2.1)
save_fig(p, "24_topics_emotions", 7.2, 7, "Topic x emotion heatmap")


# table: Information seeking and anti-AI insults, all communities, outside AI communities and by broad category

fl <- west(cat_t, c("seeks_information", "anti_ai_insult"), "broad", domain = ai_c) %>% mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(bind_rows(scoped(c("seeks_information", "anti_ai_insult")) %>% rename(group = scope), fl %>% rename(group = broad) %>% mutate(group = as.character(group))) %>%
           select(group, measure, est, se, lo, hi, n), "flags", "Information seeking and anti-AI insults, all communities, outside AI communities and by broad category")

### README
# output regsitry - output file and description
reg_d <- bind_rows(lapply(registry, function(r) tibble(file = r[["file"]], what = r[["what"]])))

# results index markdown in output directory - a log of the run
writeLines(c(sprintf("# Results of the full run: %s", basename(data_dir)), "",
             sprintf("Written %s by `03_llm_classification.R` from `%s`.", format(Sys.time(), "%Y-%m-%d %H:%M"), data_dir), "",
             "Weighted to the population of AI texts with one combined design (focal subreddits by their focal cells, the rest of each",
             "category by its category-tier texts; scripts/full_run_data.R). Shares are of texts about AI; topics can",
             sprintf("overlap. Every table has est, se, 95%% interval (lo, hi) and n (texts in the sample). Heatmap cells under %d texts are grey.", MIN_N), "",
             "| File | What it shows |", "|---|---|", sprintf("| `%s` | %s |", reg_d$file, reg_d$what)),
           file.path(out, "results_index.md"))

# completion message
cat(sprintf("%d tables and %d figures in %.0f s\n-> %s\n", sum(grepl("^tables", reg_d$file)), sum(grepl("^figures", reg_d$file)),
            as.numeric(difftime(Sys.time(), t0, units = "secs")), out))
