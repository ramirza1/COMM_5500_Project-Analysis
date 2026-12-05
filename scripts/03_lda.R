# 03_lda.R: LDA topic model on the same sample as the embedding topic model (robustness check).
#
#   Rscript scripts/03_lda.R --quick                 # small test: 300 Gibbs iterations
#   Rscript scripts/03_lda.R                         # k = 15, Gibbs, the pooled sample of the latest full 02 run
#   Rscript scripts/03_lda.R --k 10                  # another k (match the BERTopic k being compared)
#   Rscript scripts/03_lda.R --label all_sample      # the sample of a 02_topics.py --sample-only run
#   or in R / RStudio / VS Code: source("scripts/03_lda.R") with the repo folder as working directory
#
# Options: --config <paths.yaml>, --label <02 run label> (default all), --k <topics> (default 15),
#          --alpha-constant <c> (alpha = c / k; default 5), --iter, --burnin, --thin, --seed (default 100),
#          --min-docfreq <n> (default: the rule 02 uses), --docs pooled|per_subreddit, --quick
#
# Reads the sample 02_topics.py saved (laptop, <work_root>/topics/latest/<label>/sample/):
#   sample_texts.parquet   the documents BERTopic was fitted on, already cleaned, lower-cased, lemmatized and
#                          tokenized, stopwords removed (the `tokens` column). So nothing is cleaned here: both
#                          models see exactly the same documents and the same words.
#   doc_topics.parquet     (if 02 ran the models) BERTopic's topic for each document, for the comparison below
#
# Steps:
#   1. Documents: the pooled sample (default; up to 1,000 texts per subreddit x period, the documents of the pooled
#      BERTopic model) or the per-subreddit samples, from the discovery half only.
#   2. Document-feature matrix from `tokens` (quanteda), unigrams. Words in fewer than --min-docfreq documents are
#      dropped, by the same rule as BERTopic's label vocabulary: max(2, min(5, documents / 200)). Documents left
#      with no words are dropped (LDA cannot fit them) and counted.
#   3. LDA (topicmodels), Gibbs sampling, k topics, alpha = alpha_constant / k, seed fixed.
#   4. Outputs to read and to compare with BERTopic.
#
# Writes one folder per run, never overwritten: <work_root>/lda/runs/<YYYYMMDD_HHMMSS>_<label>_k<k>/ and
# latest/<label>_k<k>/, copied to <outputs_root>/lda/ (default this repo's outputs/) without the .parquet files:
#   topics.csv              topic, documents (most likely topic), share (mean topic probability), top 10 words,
#                           blank label and description columns to fill in
#   topic_terms_top25.csv   the 25 most probable words per topic, with probabilities
#   examples.csv            the 10 documents with the highest probability of each topic (snippets) to read
#   shares.csv              topic shares by subreddit x period: share of documents (most likely topic, comparable
#                           with BERTopic's one-topic-per-text shares) and mean probability
#   compare_bertopic.csv    LDA topic x BERTopic topic: documents in common, and for each LDA topic the BERTopic
#                           topic it overlaps most (if BERTopic's doc_topics.parquet is there)
#   doc_topics.parquet      id, subreddit, kind, month, period, flags, most likely topic and its probability, and
#                           every topic's probability (prob_1 ... prob_k; laptop only)
#   run_info.json           settings, documents, vocabulary, agreement with BERTopic (ARI, NMI), time
#
# Packages: install.packages(c("arrow", "dplyr", "tidyr", "readr", "yaml", "jsonlite", "quanteda", "topicmodels"))

suppressPackageStartupMessages({
  library(arrow); library(dplyr); library(tidyr); library(readr); library(yaml); library(jsonlite)
  library(quanteda); library(topicmodels)
})

SNIPPET <- 400

# --------------------------------------------------------------------------- options and paths

args <- commandArgs(trailingOnly = TRUE)
opt <- function(name, default = NULL) {
  i <- which(args == paste0("--", name))
  if (length(i)) args[i + 1] else default
}
flag <- function(name) paste0("--", name) %in% args

find_repo <- function() {
  f <- sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))           # Rscript
  if (!length(f)) f <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)           # source()
  if (length(f) && nzchar(f[1])) return(normalizePath(file.path(dirname(f[1]), "..")))
  wd <- getwd()                                                                          # line by line
  if (file.exists(file.path(wd, "scripts", "03_lda.R"))) return(normalizePath(wd))
  if (basename(wd) == "scripts") return(normalizePath(file.path(wd, "..")))
  stop("Run from the repo folder (setwd() to the COMM 5500 repo) or source the script by its path.")
}
repo <- find_repo()
cfg_path <- opt("config", file.path(repo, "config", "paths.yaml"))
if (!file.exists(cfg_path)) stop(cfg_path, " not found: copy config/paths.example.yaml to config/paths.yaml and edit it")
cfg <- read_yaml(cfg_path)
if (is.null(cfg$work_root)) stop("Set work_root in ", cfg_path)
outputs_root <- if (!is.null(cfg$outputs_root)) cfg$outputs_root else file.path(repo, "outputs")

# Model settings
quick <- flag("quick")
my_k_val <- as.integer(opt("k", "15"))                      # number of topics: match the BERTopic k compared with
my_method <- "Gibbs"                                         # Gibbs sampling (the alternative is "VEM")
my_alpha_constant <- as.numeric(opt("alpha-constant", "5"))  # alpha = constant / k: lower = fewer topics per document
my_alpha <- my_alpha_constant / my_k_val
my_seed <- as.integer(opt("seed", "100"))
gibbs_iter <- as.integer(opt("iter", if (quick) "300" else "2000"))     # Gibbs draws after burn-in
gibbs_burnin <- as.integer(opt("burnin", if (quick) "100" else "1000")) # draws discarded while the chain settles
gibbs_thin <- as.integer(opt("thin", "100"))                            # keep every nth draw
docs_set <- opt("docs", "pooled")
if (!docs_set %in% c("pooled", "per_subreddit")) stop("--docs must be pooled or per_subreddit")
label <- opt("label", "all")

sample_dir <- file.path(cfg$work_root, "topics", "latest", label, "sample")
sample_path <- file.path(sample_dir, "sample_texts.parquet")
if (!file.exists(sample_path)) stop("Not found: ", sample_path,
                                    "\nRun python scripts/02_topics.py (or --sample-only, then --label all_sample)")
started <- Sys.time()

# --------------------------------------------------------------------------- 1. documents

docs <- read_parquet(sample_path)
docs <- if (docs_set == "pooled") filter(docs, in_pooled) else filter(docs, in_per_subreddit)
cat(sprintf("%s documents (%s sample of %s) from %s\n", format(nrow(docs), big.mark = ","), docs_set, label, sample_dir))

# --------------------------------------------------------------------------- 2. document-feature matrix

# The tokens are already cleaned, lemmatized and stopword-free (02_topics.py), so they are only split on spaces
data.corpus <- corpus(docs, docid_field = "id", text_field = "tokens")
data_dfm <- dfm(tokens(data.corpus, what = "fastestword"), tolower = FALSE)
min_docfreq <- as.integer(opt("min-docfreq", max(2, min(5, nrow(docs) %/% 200))))   # BERTopic's label rule
vocab_before <- nfeat(data_dfm)
data_dfm <- dfm_trim(data_dfm, min_docfreq = min_docfreq, docfreq_type = "count")
empty <- ntoken(data_dfm) == 0
data_dfm <- data_dfm[!empty, ]
cat(sprintf("Vocabulary: %s words (%s before dropping words in fewer than %d documents); %d empty documents dropped\n",
            format(nfeat(data_dfm), big.mark = ","), format(vocab_before, big.mark = ","), min_docfreq, sum(empty)))

# --------------------------------------------------------------------------- 3. LDA

cat(sprintf("LDA: k = %d, %s, alpha = %.3g (%g / k), %d burn-in + %d iterations, seed %d ...\n",
            my_k_val, my_method, my_alpha, my_alpha_constant, gibbs_burnin, gibbs_iter, my_seed))
t0 <- Sys.time()
tm <- LDA(convert(data_dfm, to = "topicmodels"),
          k = my_k_val,
          method = my_method,
          control = list(alpha = my_alpha, seed = my_seed, burnin = gibbs_burnin, iter = gibbs_iter, thin = gibbs_thin))
fit_minutes <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
cat(sprintf("  fitted in %.1f min\n", fit_minutes))
print(get_terms(tm, 10))

# --------------------------------------------------------------------------- 4. outputs

beta <- exp(tm@beta)                               # topic x word probabilities
colnames(beta) <- tm@terms
gamma <- tm@gamma                                  # document x topic probabilities
doc_ids <- tm@documents
top_terms <- function(k, n) names(sort(beta[k, ], decreasing = TRUE))[seq_len(n)]

d <- docs[match(doc_ids, docs$id), ] |>
  select(id, subreddit, category, kind, month, period, ai, has_issue, general_only, words, text_clean)
d$topic <- max.col(gamma, ties.method = "first")   # the most likely topic (1 to k)
d$topic_prob <- gamma[cbind(seq_len(nrow(gamma)), d$topic)]

topics <- tibble(
  topic = seq_len(my_k_val),
  documents = tabulate(d$topic, nbins = my_k_val),
  share_documents = round(documents / nrow(d), 4),
  share_probability = round(colMeans(gamma), 4),
  top_terms = vapply(seq_len(my_k_val), function(k) paste(top_terms(k, 10), collapse = ", "), character(1)),
  label = "", description = "")

terms25 <- bind_rows(lapply(seq_len(my_k_val), function(k) {
  w <- sort(beta[k, ], decreasing = TRUE)[1:25]
  tibble(topic = k, rank = 1:25, term = names(w), probability = round(unname(w), 5))
}))

snip <- function(x) ifelse(nchar(x) > SNIPPET, paste0(substr(x, 1, SNIPPET), "..."), x)
examples <- bind_rows(lapply(seq_len(my_k_val), function(k) {
  o <- order(gamma[, k], decreasing = TRUE)[1:min(10, nrow(gamma))]
  tibble(topic = k, rank = seq_along(o), probability = round(gamma[o, k], 3), id = d$id[o],
         subreddit = d$subreddit[o], period = d$period[o], text = snip(d$text_clean[o]))
}))

# Shares within each subreddit x period cell (the sample is random within cells, so shares are estimated there)
gamma_df <- as_tibble(gamma, .name_repair = ~ paste0("prob_", seq_len(my_k_val)))   # prob_1 ... prob_k
cells <- bind_cols(d |> select(subreddit, period, topic), gamma_df)
share_docs <- cells |> count(subreddit, period, topic) |>
  group_by(subreddit, period) |> mutate(documents_in_cell = sum(n), share_documents = n / documents_in_cell) |>
  ungroup() |> rename(documents = n)
share_prob <- cells |> group_by(subreddit, period) |> summarise(across(starts_with("prob_"), mean), .groups = "drop") |>
  pivot_longer(starts_with("prob_"), names_to = "topic", values_to = "share_probability") |>
  mutate(topic = as.integer(sub("prob_", "", topic)))
shares <- full_join(share_docs, share_prob, by = c("subreddit", "period", "topic")) |>
  mutate(documents = coalesce(documents, 0L), share_documents = round(coalesce(share_documents, 0), 4),
         share_probability = round(share_probability, 4)) |>
  group_by(subreddit, period) |> mutate(documents_in_cell = max(documents_in_cell, na.rm = TRUE)) |> ungroup() |>
  arrange(subreddit, period, topic)

# Agreement with BERTopic on the same documents (adjusted Rand index and normalised mutual information)
ari <- function(a, b) {
  tab <- table(a, b); n <- sum(tab); c2 <- function(x) sum(choose(x, 2))
  idx <- c2(tab); ea <- c2(rowSums(tab)); eb <- c2(colSums(tab)); exp_ <- ea * eb / choose(n, 2)
  (idx - exp_) / ((ea + eb) / 2 - exp_)
}
nmi <- function(a, b) {
  p <- table(a, b) / length(a); pa <- rowSums(p); pb <- colSums(p); nz <- p > 0
  mi <- sum(p[nz] * log(p[nz] / outer(pa, pb)[nz]))
  h <- function(x) -sum(x[x > 0] * log(x[x > 0]))
  mi / sqrt(h(pa) * h(pb))
}
bert_path <- file.path(cfg$work_root, "topics", "latest", label, "doc_topics.parquet")
compare <- NULL; agreement <- list(note = "BERTopic doc_topics.parquet not found: run 02_topics.py without --sample-only")
if (file.exists(bert_path)) {
  bert <- read_parquet(bert_path)
  bert <- if (docs_set == "pooled") filter(bert, model == "pooled") else filter(bert, model != "pooled")
  bert_col <- if (paste0("topic_k", my_k_val) %in% names(bert)) paste0("topic_k", my_k_val) else "topic"
  both <- inner_join(d |> select(id, lda = topic), bert |> select(id, bertopic = all_of(bert_col)), by = "id")
  compare <- both |> count(lda, bertopic, name = "documents") |>
    group_by(lda) |> mutate(share_of_lda_topic = round(documents / sum(documents), 3)) |> ungroup() |>
    group_by(lda) |> mutate(best_match = documents == max(documents)) |> ungroup() |>
    arrange(lda, desc(documents))
  agreement <- list(bertopic_column = bert_col, documents_compared = nrow(both),
                    ari = round(ari(both$lda, both$bertopic), 3), nmi = round(nmi(both$lda, both$bertopic), 3))
  cat(sprintf("Agreement with BERTopic (%s) on %s documents: ARI %.3f, NMI %.3f\n", bert_col,
              format(nrow(both), big.mark = ","), agreement$ari, agreement$nmi))
}

# --------------------------------------------------------------------------- write

run_name <- sprintf("%s_%s_k%d", format(started, "%Y%m%d_%H%M%S"), label, my_k_val)
if (docs_set != "pooled") run_name <- paste0(run_name, "_", docs_set)
root <- file.path(cfg$work_root, "lda")
run_dir <- file.path(root, "runs", run_name)
n <- 2
while (dir.exists(run_dir)) { run_dir <- file.path(root, "runs", paste0(run_name, "_", n)); n <- n + 1 }
dir.create(run_dir, recursive = TRUE)

write_excel_csv(topics, file.path(run_dir, "topics.csv"))
write_csv(terms25, file.path(run_dir, "topic_terms_top25.csv"))
write_excel_csv(examples, file.path(run_dir, "examples.csv"))
write_csv(shares, file.path(run_dir, "shares.csv"))
if (!is.null(compare)) write_csv(compare, file.path(run_dir, "compare_bertopic.csv"))
write_parquet(bind_cols(d |> select(-text_clean), gamma_df), file.path(run_dir, "doc_topics.parquet"))
write_json(list(
  run = basename(run_dir), started = format(started, "%Y-%m-%dT%H:%M:%S"),
  finished = format(Sys.time(), "%Y-%m-%dT%H:%M:%S"), command = c("03_lda.R", args),
  sample = sample_path, docs = docs_set,
  settings = list(k = my_k_val, method = my_method, alpha_constant = my_alpha_constant, alpha = my_alpha,
                  delta = tm@control@delta, seed = my_seed, burnin = gibbs_burnin, iter = gibbs_iter,
                  thin = gibbs_thin, min_docfreq = min_docfreq),
  documents = nrow(d), empty_documents_dropped = sum(empty), vocabulary = nfeat(data_dfm),
  vocabulary_before_trim = vocab_before, tokens = sum(ntoken(data_dfm)), log_likelihood = as.numeric(logLik(tm)),
  fit_minutes = round(fit_minutes, 2), agreement_with_bertopic = agreement),
  file.path(run_dir, "run_info.json"), auto_unbox = TRUE, pretty = TRUE)

latest_name <- sub("^\\d{8}_\\d{6}_", "", basename(run_dir))
tables <- setdiff(list.files(run_dir), "doc_topics.parquet")
for (dest in c(file.path(root, "latest", latest_name), file.path(outputs_root, "lda", "runs", basename(run_dir)),
               file.path(outputs_root, "lda", "latest", latest_name))) {
  local <- startsWith(dest, root)
  dir.create(dest, recursive = TRUE, showWarnings = FALSE)
  files <- if (local) list.files(run_dir) else tables
  ok <- suppressWarnings(file.copy(file.path(run_dir, files), dest, overwrite = TRUE))
  if (!all(ok)) cat("  Not updated (open in Excel?):", file.path(dest, files[!ok]), "\n")
}
cat(sprintf("Done in %.1f min -> %s\nStart with topics.csv and examples.csv; compare_bertopic.csv for the overlap.\n",
            as.numeric(difftime(Sys.time(), started, units = "mins")), run_dir))
