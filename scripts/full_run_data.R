# Shared by 08_audit_full_run.R and 09_results.R: the full run's outputs as analysis tables, the sampling weights, and
# weighted estimates with design-based intervals. Needs dplyr, tidyr, readr, arrow, yaml, jsonlite.
#
# The sample (07_full_classification.R, config/allocation.csv) has two tiers of strata ("cells"):
#   focal     17 subreddits x kind (posts, comments) x period or quarter
#   category  10 categories x period, posts and comments together, each category's subreddits all included (its
#             focal subreddits too)
# Within a cell every text had the same chance of selection, so a text's weight is N / n: the cell's AI texts in the
# population (allocation N) over its texts with a valid answer. The tiers overlap, so they are never pooled:
#   estimates for all communities, categories and broad categories use the category tier;
#   estimates for focal subreddits (and the three case studies) use the focal tier.
# Intervals: Taylor linearisation of a weighted mean (a ratio) with strata = cells, units outside the domain set to
# zero, no finite-population correction (conservative). Shares are means of 0/1 indicators.

BROAD <- c(`AI communities` = "AI communities", Tech = "Tech", `Politics: general` = "Politics",
           `Politics: ideological` = "Politics", `Politics: partisan` = "Politics", `Cross-partisan Q&A` = "Politics",
           `State and local` = "State and local", Environment = "Environment", `Work and creative` = "Work and creative",
           `General (comparator)` = "AskReddit")
BROAD_ORDER <- c("AI communities", "Tech", "Politics", "State and local", "Environment", "Work and creative", "AskReddit")
CATEGORY_ORDER <- c("AI communities", "Tech", "Politics: general", "Politics: ideological", "Politics: partisan",
                    "Cross-partisan Q&A", "State and local", "Environment", "Work and creative", "General (comparator)")
PERIOD_ORDER <- c("before ChatGPT", "Dec 2022-2023", "2024", "2025", "2026 (Jan-Oct)")
CASE_STUDIES <- c("antiai", "accelerate", "technology")
EMOTION_ORDER <- c("anger", "disgust", "fear", "sadness", "disappointment", "joy", "excitement", "optimism", "relief",
                   "amusement", "none")

# The run folder: --run, else <outputs_root>/full_run/<model>_<codebook>[_no_reasoning] from config/full_run.yaml
full_run_dir <- function(repo, outputs_root, run = NULL) {
  if (!is.null(run)) return(run)
  s <- yaml::read_yaml(file.path(repo, "config", "full_run.yaml"))
  file.path(outputs_root, "full_run", paste0(gsub("[^A-Za-z0-9._-]", "_", s$model), "_", s$codebook %||% "v2",
                                             if (!isTRUE(s$reasoning)) "_no_reasoning"))
}
`%||%` <- function(a, b) if (is.null(a) || length(a) == 0) b else a

# Everything the analysis needs, with weights. Returns a list:
#   texts    one row per text: sample columns, the codes, broad, alloc_kind, stratum, N, n_valid, w (NA when the answer
#            is not valid), text_valence (mean over its targets), valence_ai_technology, valence_ai_companies, quarter
#   targets  one row per text and target (valid answers only), with the text's tier, weight and grouping columns
#   topics   one row per text and topic (idem)
#   cells    cells.csv with n_in_run and n_valid
#   codebook codebook_<v>.csv; info: run_info.json
load_full_run <- function(run_dir, repo) {
  need <- c("classifications.parquet", "targets.csv", "topics.csv", "cells.csv")
  miss <- need[!file.exists(file.path(run_dir, need))]
  if (length(miss)) stop("Not in ", run_dir, ": ", paste(miss, collapse = ", "))
  info <- if (file.exists(file.path(run_dir, "run_info.json"))) jsonlite::fromJSON(file.path(run_dir, "run_info.json")) else list()
  codebook <- readr::read_csv(file.path(repo, info$codebook %||% "config/codebook_v2.csv"), show_col_types = FALSE)
  cls <- arrow::read_parquet(file.path(run_dir, "classifications.parquet")) |> dplyr::as_tibble()
  cells <- readr::read_csv(file.path(run_dir, "cells.csv"), show_col_types = FALSE)
  tg <- readr::read_csv(file.path(run_dir, "targets.csv"), col_types = readr::cols(id = "c", target = "c", other_name = "c",
                                                                                  valence = "d"))
  tp <- readr::read_csv(file.path(run_dir, "topics.csv"), col_types = readr::cols(.default = "c"))
  for (v in c("valid", "relevant", "seeks_information", "anti_ai_insult", "ok"))
    if (v %in% names(cls)) cls[[v]] <- as.logical(cls[[v]])
  cls <- cls |>
    dplyr::mutate(alloc_kind = ifelse(tier == "category", "posts and comments", paste0(kind, "s")),
                  stratum = paste(tier, group, alloc_kind, cell, sep = " | "),
                  broad = unname(BROAD[category]),
                  quarter = paste0(substr(month, 1, 4), "Q", (as.integer(substr(month, 6, 7)) - 1) %/% 3 + 1))
  cells <- cells |> dplyr::mutate(stratum = paste(tier, group, kind, cell, sep = " | "))
  per_cell <- cls |> dplyr::group_by(stratum) |>
    dplyr::summarise(n_in_run = dplyr::n(), n_valid = sum(valid %in% TRUE), .groups = "drop")
  cells <- dplyr::left_join(cells, per_cell, by = "stratum") |>
    dplyr::mutate(dplyr::across(c(n_in_run, n_valid), ~ dplyr::coalesce(.x, 0L)))
  cls <- cls |> dplyr::left_join(dplyr::select(cells, stratum, N, n_valid), by = "stratum") |>
    dplyr::mutate(w = ifelse(valid %in% TRUE & n_valid > 0, N / n_valid, NA_real_))
  tg <- dplyr::semi_join(tg, dplyr::filter(cls, valid %in% TRUE, relevant %in% TRUE), by = "id")
  tv <- tg |> dplyr::group_by(id) |>
    dplyr::summarise(text_valence = if (all(is.na(valence))) NA_real_ else mean(valence, na.rm = TRUE),
                     valence_ai_technology = mean(valence[target == "ai_technology"]) %||% NA_real_,
                     valence_ai_companies = mean(valence[target == "ai_companies"]) %||% NA_real_,
                     n_targets = dplyr::n(), .groups = "drop") |>
    dplyr::mutate(dplyr::across(c(valence_ai_technology, valence_ai_companies), ~ ifelse(is.nan(.x), NA_real_, .x)))
  cls <- cls |> dplyr::left_join(tv, by = "id") |>
    dplyr::mutate(n_targets = ifelse(relevant %in% TRUE & valid %in% TRUE, dplyr::coalesce(n_targets, 0L), NA_integer_))
  keep <- c("id", "tier", "stratum", "w", "subreddit", "category", "broad", "kind", "period", "quarter")
  tp <- dplyr::semi_join(tp, dplyr::filter(cls, valid %in% TRUE, relevant %in% TRUE), by = "id") |>
    dplyr::left_join(cls[keep], by = "id")
  tg <- tg |> dplyr::left_join(cls[c(keep, "arousal")], by = "id")
  list(texts = cls, targets = tg, topics = tp, cells = cells, codebook = codebook, info = info)
}

# Weighted mean of y over a domain, with a design-based standard error and 95% interval.
#   y: numeric (NA outside the domain or missing); w: weights; stratum: cells. All three over the whole tier frame.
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
  v <- sum(ifelse(nh > 1, nh / (nh - 1) * ss, 0))
  se <- sqrt(v)
  c(est = R, se = se, lo = R - 1.96 * se, hi = R + 1.96 * se, n = n)
}

# west1 for each group of `by` (columns of d), and for each column in ys. d: the tier frame (one row per text,
# weights NA where not valid). domain: a logical vector over d's rows (e.g. AI-relevant). Returns a long tibble:
# by columns, measure, est, se, lo, hi, n (texts in the domain and group).
west <- function(d, ys, by = character(), domain = rep(TRUE, nrow(d))) {
  groups <- if (length(by)) unique(d[by]) else tibble::tibble(.all = 1)
  out <- list()
  for (g in seq_len(nrow(groups))) {
    in_g <- if (length(by)) Reduce(`&`, lapply(by, function(b) d[[b]] %in% groups[[b]][g])) else rep(TRUE, nrow(d))
    for (yc in ys) {
      y <- as.numeric(d[[yc]]); y[!(in_g & domain)] <- NA
      e <- west1(y, d$w, d$stratum)
      out[[length(out) + 1]] <- tibble::tibble(!!!as.list(groups[g, by, drop = FALSE]), measure = yc,
                                               est = e[["est"]], se = e[["se"]], lo = e[["lo"]], hi = e[["hi"]],
                                               n = as.integer(e[["n"]]))
    }
  }
  dplyr::bind_rows(out)
}

# One 0/1 column per code for a "a; b; c" list column (e.g. topics), named prefix_code
indicator_cols <- function(x, codes, prefix) {
  parts <- strsplit(ifelse(is.na(x), "", x), ";\\s*")
  m <- vapply(codes, function(cd) vapply(parts, function(p) as.numeric(cd %in% p), 0), numeric(length(x)))
  m <- matrix(m, nrow = length(x), dimnames = list(NULL, paste0(prefix, codes)))
  tibble::as_tibble(m)
}
