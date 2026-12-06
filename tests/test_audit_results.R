# Tests for 08_audit_full_run.R, 09_results.R and scripts/full_run_data.R on a fake full run (tests/fake_full_run.R).
#   Rscript tests/test_audit_results.R          from the repo folder (set RESULTS_TEST_DIR to keep the outputs)

suppressPackageStartupMessages({ library(dplyr); library(readr) })
repo <- normalizePath(if (file.exists("scripts/08_audit_full_run.R")) "." else "..")
source(file.path(repo, "tests", "fake_full_run.R"))
source(file.path(repo, "scripts", "helpers.R")); source(file.path(repo, "scripts", "full_run_data.R"))
fails <- 0
check <- function(label, ok) { cat(if (isTRUE(ok)) "ok  " else "FAIL", label, "\n"); if (!isTRUE(ok)) fails <<- fails + 1 }
tmp <- Sys.getenv("RESULTS_TEST_DIR", file.path(tempdir(), "results_test"))
unlink(tmp, recursive = TRUE); dir.create(tmp, recursive = TRUE)
run_dir <- file.path(tmp, "outputs", "full_run", "claude-haiku-5-5_v2_no_reasoning")
truth <- make_fake_full_run(run_dir, repo)
cfg <- file.path(tmp, "paths.yaml"); writeLines(sprintf('outputs_root: "%s"', file.path(tmp, "outputs")), cfg)

# 1. Weights and the estimator
fr <- load_full_run(run_dir, repo)
x <- fr$texts
wsum <- x |> filter(valid) |> group_by(stratum) |> summarise(W = sum(w), N = first(N), .groups = "drop")
check("weights: N / valid answers, summing to N in every cell", isTRUE(all.equal(wsum$W, wsum$N)) && all(is.na(x$w[!x$valid])))
d <- filter(x, tier == "category") |> mutate(coding = ifelse(relevant %in% TRUE, as.numeric(grepl("coding_with_ai", topics)), NA))
est <- west(d, "coding", by = "period", domain = d$relevant %in% TRUE) |> left_join(truth$truth_coding, by = "period")
check("weighted share = the population share worked out by hand, in every period",
      isTRUE(all.equal(est$est, est$share_coding, tolerance = 1e-9)) && all(est$est > 0.85))
check("interval: positive standard error, contains the estimate", all(est$se > 0) && all(est$lo < est$est & est$hi > est$est))
cst <- west(tibble(y = c(1, 0, 1, 0), w = 1, stratum = "a"), "y")
check("estimator on a simple random sample: mean 0.5, se = sqrt(var/n)", abs(cst$est - 0.5) < 1e-12 &&
        abs(cst$se - sqrt(var(c(1, 0, 1, 0)) / 4)) < 1e-12)
check("text valence: the mean of the text's targets; AI technology valence by subreddit as built",
      all(abs(x$valence_ai_technology[x$group == "antiai" & !is.na(x$valence_ai_technology)] + 0.8) < 1e-12) &&
        all(abs(x$valence_ai_technology[x$group == "accelerate" & !is.na(x$valence_ai_technology)] - 0.8) < 1e-12))

# 2. The audit
run_r <- function(script, ...) system2(file.path(R.home("bin"), "Rscript"), c(file.path(repo, "scripts", script), "--config", cfg, ...),
                                        stdout = TRUE, stderr = TRUE, env = "LC_ALL=C.UTF-8")
a <- run_r("08_audit_full_run.R", "--expected", truth$n)
if (!is.null(attr(a, "status"))) cat(a, sep = "\n")
ad <- file.path(tmp, "outputs", "results", basename(run_dir), "audit")
md <- if (file.exists(file.path(ad, "audit.md"))) readLines(file.path(ad, "audit.md")) else ""
check("audit runs and writes audit.md", is.null(attr(a, "status")) && length(md) > 50)
check("audit: counts", any(grepl(sprintf("Texts in the run: %s; unique ids: %s ok", format(truth$n, big.mark = ","),
                                         format(truth$n, big.mark = ",")), md, fixed = TRUE)) &&
        any(grepl(sprintf("valid: %s", format(truth$n_valid, big.mark = ",")), md, fixed = TRUE)))
check("audit: the short cell is reported", any(grepl("Cells short of their allocation (too few eligible texts): 1, 10 texts short", md, fixed = TRUE)))
bs <- read_csv(file.path(ad, "by_focal_subreddit.csv"), show_col_types = FALSE)
check("audit: per subreddit, r/jobs has 1 short cell and 290 of 300 drawn", bs$cells_short[bs$subreddit == "jobs"] == 1 &&
        bs$drawn[bs$subreddit == "jobs"] == 290 && all(bs$cells_short[bs$subreddit != "jobs"] == 0))
rs <- read_csv(file.path(ad, "relevance_by_scope.csv"), show_col_types = FALSE)
check("audit: relevance higher in keyword-matched communities than whole AI communities (as built: 0.9 vs 0.7)",
      rs$share_about_ai[rs$scope == "keyword-matched communities"] > rs$share_about_ai[rs$scope == "whole AI communities"])
emo <- read_csv(file.path(ad, "emotions.csv"), show_col_types = FALSE)
check("audit: emotions and none add up to every text about AI", sum(emo$texts) == truth$n_ai && abs(sum(emo$share) - 1) < 1e-9)
miss <- read_csv(file.path(ad, "missing_data.csv"), show_col_types = FALSE)
check("audit: missing data by reason (1 text without a valid answer)", miss$texts[1] == 1)
check("audit: no false flags on clean fake data", any(grepl("Every check passed", md)))
check("audit figures", file.exists(file.path(ad, "arousal_distribution.png")) && file.exists(file.path(ad, "valence_distribution.png")))

# 3. The results
r <- run_r("09_results.R")
if (!is.null(attr(r, "status"))) cat(tail(r, 30), sep = "\n")
rd <- file.path(tmp, "outputs", "results", basename(run_dir))
check("results run", is.null(attr(r, "status")))
tpt <- read_csv(file.path(rd, "tables", "topics_by_period.csv"), show_col_types = FALSE) |>
  filter(topic == "coding_with_ai", scope == "All communities") |> left_join(truth$truth_coding, by = "period")
check("results: weighted topic share by period equals the truth", nrow(tpt) == 5 && isTRUE(all.equal(tpt$est, tpt$share_coding, tolerance = 1e-9)))
tov <- read_csv(file.path(rd, "tables", "topics_overall.csv"), show_col_types = FALSE)
check("results: overall topic table has every topic for both scopes, with an interval and an unweighted n",
      nrow(tov) == 2 * sum(fr$codebook$field == "topic") && all(c("est", "lo", "hi", "n") %in% names(tov)) &&
        setequal(tov$scope, c("All communities", "Outside AI communities")))
va <- read_csv(file.path(rd, "tables", "valence_arousal_by_focal_subreddit.csv"), show_col_types = FALSE)
check("results: AI technology valence by focal subreddit as built (antiai -0.8, accelerate +0.8)",
      abs(va$valence_ai_technology[va$subreddit == "antiai"] + 0.8) < 1e-9 && abs(va$valence_ai_technology[va$subreddit == "accelerate"] - 0.8) < 1e-9 &&
        abs(va$arousal[va$subreddit == "antiai"] - 80) < 1e-9)
em2 <- read_csv(file.path(rd, "tables", "emotions_overall.csv"), show_col_types = FALSE)
check("results: emotion shares (weighted) add up to 100% of texts about AI", abs(sum(em2$est) - 1) < 1e-9)
figs <- list.files(file.path(rd, "figures"), "\\.png$")
check(sprintf("results: figures written (%d)", length(figs)), length(figs) >= 20)
check("results: README lists every table and figure", file.exists(file.path(rd, "README.md")) &&
        all(vapply(figs, function(f) any(grepl(f, readLines(file.path(rd, "README.md")), fixed = TRUE)), TRUE)))

cat(if (fails) sprintf("%d test(s) failed\n", fails) else "All tests passed.\n")
quit(status = if (fails) 1 else 0)
