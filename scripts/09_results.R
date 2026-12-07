# 09_results.R: weighted results of the full classification run (07): topics, valence and arousal, discrete emotions,
# and topics by affect, as tables and figures (analysis plan, 6 Dec).
#
#   Rscript scripts/09_results.R                  # the run in config/full_run.yaml
#   Rscript scripts/09_results.R --run <folder>   # another run folder;  --min-n 30: cells shown in heatmaps
#
# Weighting (scripts/full_run_data.R): one combined design. Focal subreddits' posts and comments are represented by
# their focal cells; the rest of each category, per period, by the category-tier texts from its other subreddits;
# each text weighted by its stratum's N / valid answers, so estimates describe the population of AI texts, not the
# drawn sample. Every estimate uses this one frame (subreddit-level ones: the 17 focal subreddits). "All communities"
# is dominated by the AI communities, which hold most AI texts; "Outside AI communities" is shown beside it. Every
# estimate has a 95% interval (strata of the combined design) and its unweighted n.
# Topics, emotions and flags are shares of texts about AI; a text can have several topics, so topic shares add up to
# more than 100% (normalised only in the composition figure). Valence: a text's valence is the mean over its targets,
# averaged over texts; valence toward a target uses the texts that evaluate it. Arousal is per text.
#
# Writes <outputs_root>/figures/R*.png, <outputs_root>/tables/*.csv and <outputs_root>/results_index.md (what each one
# shows), short paths because Windows cuts file names past 260 characters. Heatmap cells with fewer than --min-n texts
# are left grey and unlabelled. --subreddits: the subreddit config (series starts; default config/subreddits.csv).
#
# Packages: install.packages(c("arrow", "dplyr", "tidyr", "readr", "yaml", "jsonlite", "ggplot2", "scales")); "ggrepel"
# (optional) keeps scatterplot labels apart

suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(readr); library(ggplot2) })
args <- commandArgs(trailingOnly = TRUE)
opt <- function(name, default = NULL) { i <- which(args == paste0("--", name)); if (length(i)) args[i + 1] else default }
here <- local({ f <- sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))
                if (length(f)) dirname(f[1]) else if (file.exists("scripts/helpers.R")) "scripts" else "." })
source(file.path(here, "helpers.R")); source(file.path(here, "full_run_data.R"))
repo <- find_repo("09_results.R")
cfg <- yaml::read_yaml(opt("config", file.path(repo, "config", "paths.yaml")))
outputs_root <- if (!is.null(cfg$outputs_root)) cfg$outputs_root else file.path(repo, "outputs")
run_dir <- full_run_dir(repo, outputs_root, opt("run"))
MIN_N <- as.integer(opt("min-n", "30"))
out <- outputs_root
dir.create(file.path(out, "tables"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(out, "figures"), recursive = TRUE, showWarnings = FALSE)
t0 <- Sys.time()
fr <- load_full_run(run_dir, repo, opt("subreddits", file.path(repo, "config", "subreddits.csv")))
cb <- fr$codebook
cat(sprintf("%s texts; weighting and estimating\n", format(nrow(fr$texts), big.mark = ",")))

# --------------------------------------------------------------------------- labels, colours, theme

topic_codes <- cb$code[cb$field == "topic"]; topic_label <- setNames(cb$label[cb$field == "topic"], topic_codes)
topic_group <- setNames(cb$group[cb$field == "topic"], topic_codes)
target_codes <- cb$code[cb$field == "target"]
TARGET_SHORT <- c(ai_technology = "AI technology", ai_products = "AI products", ai_companies = "AI companies",
                  businesses_non_ai = "Businesses (not AI)", government = "Government", foreign_countries = "Foreign countries",
                  data_centers = "Data centers", economic_system = "Economic system", pro_ai_people = "Pro-AI people",
                  anti_ai_people = "Anti-AI people", artists_creators = "Artists and creators", reddit_users = "Reddit users",
                  self = "The writer", other = "Other")
target_label <- function(x) ifelse(x %in% names(TARGET_SHORT), TARGET_SHORT[x], x)
emotion_codes <- intersect(EMOTION_ORDER, cb$code[cb$field == "emotion"])
EMO_LABEL <- setNames(tools::toTitleCase(emotion_codes), emotion_codes)
EMO_COL <- c(anger = "#CC3311", disgust = "#882255", fear = "#AA4499", sadness = "#332288", disappointment = "#6699CC",
             joy = "#DDCC77", excitement = "#EE7733", optimism = "#117733", relief = "#44AA99", amusement = "#88CCEE",
             none = "#BBBBBB")
CASE_COL <- c(antiai = "#CC3311", accelerate = "#0077BB", technology = "#555555")
SCOPE_COL <- c(`All communities` = "#0077BB", `Outside AI communities` = "#EE7733")
BANDS <- c("very negative", "negative", "neutral", "positive", "very positive")
BAND_COL <- setNames(c("#B35806", "#F1A340", "#E0E0E0", "#998EC3", "#542788"), BANDS)
th <- theme_minimal(base_size = 9) +
  theme(panel.grid.minor = element_blank(), plot.title.position = "plot", plot.caption.position = "plot",
        plot.title = element_text(size = 10), plot.subtitle = element_text(size = 8, colour = "grey30"),
        plot.caption = element_text(size = 7, colour = "grey40", hjust = 0), legend.position = "bottom",
        axis.text = element_text(size = 7.5), strip.text = element_text(size = 8.5, hjust = 0))
pct <- scales::label_percent(accuracy = 1)
rev_f <- function(v) { v <- as.factor(v); factor(v, rev(levels(v))) }
WEIGHT_NOTE <- "Weighted to the population of AI texts; 95% intervals; n = texts in the sample."
registry <- list()
reg <- function(file, what) registry[[length(registry) + 1]] <<- c(file = file, what = what)
save_tbl <- function(d, name, what) { write_csv(d, file.path(out, "tables", paste0(name, ".csv")), na = ""); reg(paste0("tables/", name, ".csv"), what) }
save_fig <- function(p, name, w, h, what) {
  name <- paste0("R", name)                                         # R: results (F*: the descriptive figures)
  ggsave(file.path(out, "figures", paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
  reg(paste0("figures/", name, ".png"), what)
}
heat <- function(d, x, y, title, subtitle, caption, signed = FALSE, value = "est", label_fun = function(v) round(100 * v),
                 legend = "Share of texts about AI") {
  d <- d |> mutate(.show = n >= MIN_N, .fill = ifelse(.show, .data[[value]], NA_real_),
                   .lab = ifelse(.show, label_fun(.data[[value]]), ""))
  p <- ggplot(d, aes(.data[[x]], .data[[y]], fill = .fill)) + geom_tile(colour = "white", linewidth = 0.4) +
    geom_text(aes(label = .lab, colour = abs(.fill) > (if (signed) 0.45 else 0.6 * max(abs(.fill), na.rm = TRUE))), size = 2.5,
              show.legend = FALSE) +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), na.value = "grey15") +
    labs(title = title, subtitle = subtitle, caption = caption, x = NULL, y = NULL) + th +
    theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 30, hjust = 1), legend.key.height = unit(0.3, "cm"))
  if (signed) p + scale_fill_gradient2(low = "#B35806", mid = "#F7F7F7", high = "#542788", midpoint = 0, limits = c(-1, 1),
                                       na.value = "grey92", name = "Mean valence")
  else p + scale_fill_gradient(low = "#F7FBFF", high = "#08306B", na.value = "grey92", labels = pct, name = legend,
                               limits = c(0, NA))
}

# --------------------------------------------------------------------------- analysis frames

x <- fr$texts |> mutate(ai = valid %in% TRUE & relevant %in% TRUE)
ind_t <- indicator_cols(x$topics, topic_codes, "t_"); ind_t[!x$ai, ] <- NA
ind_e <- as_tibble(sapply(emotion_codes, function(e) ifelse(x$ai, as.numeric(x$emotion %in% e), NA))); names(ind_e) <- paste0("e_", emotion_codes)
ind_et <- indicator_cols(x$emotion_targets, target_codes, "et_"); ind_et[!x$ai, ] <- NA
tv <- fr$targets |> group_by(id, target) |> summarise(v = mean(valence, na.rm = TRUE), .groups = "drop") |>
  pivot_wider(names_from = target, values_from = v, names_prefix = "v_")
for (tc in target_codes) if (!paste0("v_", tc) %in% names(tv)) tv[[paste0("v_", tc)]] <- NA_real_
x <- bind_cols(x, ind_t, ind_e, ind_et) |> left_join(tv, by = "id")
for (tc in target_codes) x[[paste0("has_", tc)]] <- ifelse(x$ai, as.numeric(!is.na(x[[paste0("v_", tc)]])), NA)
band_of <- function(v) as.character(cut(v, c(-Inf, -0.6, -0.2, 0.2, 0.6, Inf), labels = BANDS, right = FALSE))
x$band_ai <- band_of(x$valence_ai_technology)
for (b in BANDS) x[[paste0("b_", gsub(" ", "_", b))]] <- ifelse(is.na(x$band_ai), NA, as.numeric(x$band_ai == b))
x$outside_ai <- ifelse(x$category == "AI communities", "AI communities", "Outside AI communities")
focal_subs <- unique(x$subreddit[x$tier == "focal"])
x$focal_sub <- ifelse(x$subreddit %in% focal_subs, x$subreddit, NA_character_)
fx <- filter(x, in_frame)                                         # the combined design's frame
cat_t <- fx; foc <- fx
ai_c <- cat_t$ai; ai_f <- foc$ai & !is.na(foc$focal_sub)
n_cat <- sum(ai_c); n_foc <- sum(ai_f)
lab_topics <- function(d) d |> mutate(topic = sub("^t_", "", measure), topic_label = unname(topic_label[topic]),
                                      topic_group = unname(topic_group[topic]))
scoped <- function(ys, by = character(), domain_extra = TRUE) {   # all communities, and outside AI communities
  a <- west(cat_t, ys, by, domain = ai_c & domain_extra) |> mutate(scope = "All communities")
  o <- west(cat_t, ys, by, domain = ai_c & domain_extra & cat_t$category != "AI communities") |> mutate(scope = "Outside AI communities")
  bind_rows(a, o)
}
order_periods <- function(d) d |> mutate(period = factor(period, PERIOD_ORDER))
y26 <- cat_t$period == "2026 (Jan-Oct)"
cap_cat <- function(extra = "") paste0(WEIGHT_NOTE, " ", format(n_cat, big.mark = ","), " texts about AI.", extra)
cap_foc <- function(extra = "") paste0(WEIGHT_NOTE, " Focal subreddits: ", format(n_foc, big.mark = ","), " texts about AI.", extra)
grey_note <- sprintf(" Grey: fewer than %d texts.", MIN_N)

# --------------------------------------------------------------------------- 1. topics

tcols <- paste0("t_", topic_codes)
t_all <- scoped(tcols) |> lab_topics()
save_tbl(t_all |> select(scope, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_overall",
         "Share of texts about AI with each topic, all communities and outside AI communities")
ord <- t_all |> filter(scope == "All communities") |> arrange(est) |> pull(topic_label)
p <- ggplot(t_all |> mutate(topic_label = factor(topic_label, ord)), aes(est, topic_label, colour = scope)) +
  geom_pointrange(aes(xmin = lo, xmax = hi), position = position_dodge(width = 0.6), size = 0.25, linewidth = 0.4) +
  scale_colour_manual(values = SCOPE_COL, name = NULL) + scale_x_continuous(labels = pct, limits = c(0, NA)) +
  labs(title = "Topics of texts about AI", subtitle = "Share of texts about AI with each topic (a text can have several)",
       x = "Share of texts about AI", y = NULL, caption = cap_cat()) + th
save_fig(p, "01_topics_overall", 7.2, 6, "Topic prevalence, all communities vs outside AI communities")

t_per <- scoped(tcols, "period") |> lab_topics() |> order_periods()
save_tbl(t_per |> select(scope, period, topic, topic_label, topic_group, est, se, lo, hi, n) |> arrange(scope, topic, period),
         "topics_by_period", "Topic prevalence by period, all communities and outside AI communities")
p <- heat(filter(t_per, scope == "All communities") |> mutate(topic_label = factor(topic_label, ord)), "period", "topic_label",
          "Topics of texts about AI by period, all communities", "Share of texts about AI with each topic (%)", cap_cat(grey_note))
save_fig(p, "02_topics_by_period_heatmap", 6.2, 6.8, "Topic x period heatmap, all communities")
top8 <- head(rev(ord), 8)
p <- ggplot(filter(t_per, scope == "All communities", topic_label %in% top8),
            aes(period, est, group = topic_label, colour = topic_label)) +
  geom_line(linewidth = 0.6) + geom_point(size = 1.2) +
  geom_text(data = filter(t_per, scope == "All communities", topic_label %in% top8, period == "2026 (Jan-Oct)"),
            aes(label = topic_label), hjust = 0, nudge_x = 0.08, size = 2.6, show.legend = FALSE) +
  scale_x_discrete(expand = expansion(add = c(0.3, 2.2))) + scale_y_continuous(labels = pct, limits = c(0, NA)) +
  scale_colour_manual(values = c("#0077BB", "#33BBEE", "#009988", "#EE7733", "#CC3311", "#EE3377", "#555555", "#AA4499"), guide = "none") +
  labs(title = "The eight most common topics over time, all communities", x = NULL, y = "Share of texts about AI", caption = cap_cat()) + th
save_fig(p, "03_topics_by_period_lines", 7.2, 4.2, "Top 8 topics over time, all communities")

t_br <- west(cat_t, tcols, "broad", domain = ai_c) |> lab_topics() |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(t_br |> select(broad, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_broad_category", "Topic prevalence by broad category")
p <- heat(t_br |> mutate(topic_label = factor(topic_label, ord)), "broad", "topic_label", "Topics of texts about AI by broad category",
          "Share of texts about AI with each topic (%)", cap_cat(grey_note))
save_fig(p, "04_topics_by_broad_category", 6.4, 6.8, "Topic x broad category heatmap")
t_ca <- west(cat_t, tcols, "category", domain = ai_c) |> lab_topics() |> mutate(category = factor(category, CATEGORY_ORDER))
save_tbl(t_ca |> select(category, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_category", "Topic prevalence by detailed category")
p <- heat(t_ca |> mutate(topic_label = factor(topic_label, ord)), "category", "topic_label", "Topics of texts about AI by category",
          "Share of texts about AI with each topic (%)", cap_cat(grey_note))
save_fig(p, "05_topics_by_category", 7.2, 7, "Topic x detailed category heatmap")
t_fo <- west(foc, tcols, "focal_sub", domain = ai_f) |> filter(!is.na(focal_sub)) |> rename(subreddit = focal_sub) |> lab_topics()
sub_ord <- foc |> filter(!is.na(focal_sub)) |> distinct(subreddit, category) |> mutate(category = factor(category, CATEGORY_ORDER)) |> arrange(category, subreddit) |> pull(subreddit)
save_tbl(t_fo |> select(subreddit, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_focal_subreddit", "Topic prevalence by focal subreddit")
p <- heat(t_fo |> mutate(topic_label = factor(topic_label, ord), subreddit = factor(paste0("r/", subreddit), paste0("r/", sub_ord))),
          "subreddit", "topic_label", "Topics of texts about AI by focal subreddit", "Share of texts about AI with each topic (%)", cap_foc(grey_note))
save_fig(p, "06_topics_by_focal_subreddit", 7.2, 7.2, "Topic x focal subreddit heatmap (subreddits ordered by category)")
t_cs <- west(foc, tcols, c("focal_sub", "period"), domain = foc$ai & foc$subreddit %in% CASE_STUDIES) |>
  filter(focal_sub %in% CASE_STUDIES) |> rename(subreddit = focal_sub) |> lab_topics() |> order_periods()
save_tbl(t_cs |> select(subreddit, period, topic, topic_label, est, se, lo, hi, n) |> arrange(subreddit, topic, period),
         "topics_case_studies_by_period", "Topic prevalence by period in r/antiai, r/accelerate and r/technology")
p <- heat(t_cs |> mutate(topic_label = factor(topic_label, ord), subreddit = factor(paste0("r/", subreddit), paste0("r/", CASE_STUDIES))),
          "period", "topic_label", "Topics over time in the three case-study communities", "Share of texts about AI with each topic (%)",
          cap_foc(grey_note)) + facet_wrap(~ subreddit, nrow = 1)
save_fig(p, "07_topics_case_studies", 7.2, 7, "Topic x period heatmaps for r/antiai, r/accelerate, r/technology")

frac <- cat_t |> filter(ai) |> select(id, w, broad, all_of(tcols)) |>
  mutate(k = rowSums(across(all_of(tcols)))) |> filter(k > 0) |>
  pivot_longer(all_of(tcols), names_to = "topic", values_to = "has") |> filter(has == 1) |>
  mutate(topic = sub("^t_", "", topic), topic_group = unname(topic_group[topic]), share = w / k)
comp <- bind_rows(frac |> mutate(broad = "All communities"), frac) |> group_by(broad, topic_group) |>
  summarise(s = sum(share), .groups = "drop") |> group_by(broad) |> mutate(share = s / sum(s)) |> ungroup() |>
  mutate(broad = factor(broad, c("All communities", BROAD_ORDER)))
save_tbl(comp |> select(broad, topic_group, share), "topic_group_composition_by_broad",
         "Composition of AI talk by topic group (each text's weight split equally among its topics; adds to 100%)")
p <- ggplot(comp, aes(share, rev_f(broad), fill = topic_group)) + geom_col(width = 0.7) +
  scale_x_continuous(labels = pct, expand = c(0, 0)) +
  scale_fill_manual(values = c("#0077BB", "#33BBEE", "#009988", "#EE7733", "#CC3311"), name = NULL) +
  guides(fill = guide_legend(nrow = 2)) +
  labs(title = "What AI talk is about, by community type", subtitle = "Topic groups, normalised to 100% (multi-topic texts split equally)",
       x = NULL, y = NULL, caption = cap_cat()) + th
save_fig(p, "08_topic_groups_by_broad_category", 7.2, 3.8, "Normalised composition by topic group and broad category (stacked)")

newt <- x |> filter(ai, !is.na(proposed_new_topic)) |> mutate(t = tolower(trimws(proposed_new_topic))) |>
  group_by(proposed_new_topic = t) |> summarise(texts = n(), weighted = sum(w, na.rm = TRUE), .groups = "drop") |>
  arrange(desc(texts))
save_tbl(newt, "proposed_new_topics", "Proposed new topics (texts about AI that fit no topic), all of the run, by count")
p <- ggplot(head(newt, 10) |> mutate(proposed_new_topic = factor(proposed_new_topic, rev(proposed_new_topic))), aes(texts, proposed_new_topic)) +
  geom_col(fill = "#555555", width = 0.7) + scale_x_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(title = "Ten most frequent proposed new topics", subtitle = sprintf("Of %s texts about AI with no codebook topic (whole run, unweighted)",
                                                                           format(sum(!is.na(x$proposed_new_topic) & x$ai), big.mark = ",")),
       x = "Texts", y = NULL) + th
save_fig(p, "09_proposed_new_topics", 6, 3.4, "Top 10 proposed new topics")

# --------------------------------------------------------------------------- 2. valence and arousal

va_cols <- c("arousal", "text_valence", "valence_ai_technology")
VA_LABEL <- c(arousal = "Arousal (0-100)", text_valence = "Valence, mean over targets", valence_ai_technology = "Valence toward AI technology",
              valence_ai_companies = "Valence toward AI companies")
va_per <- scoped(va_cols, "period") |> order_periods()
save_tbl(va_per |> select(scope, period, measure, est, se, lo, hi, n), "valence_arousal_by_period", "Arousal and valence by period")
p <- ggplot(va_per |> mutate(measure = factor(VA_LABEL[measure], VA_LABEL)), aes(period, est, colour = scope, group = scope)) +
  geom_hline(data = data.frame(measure = factor(VA_LABEL[2:3], VA_LABEL), y = 0), aes(yintercept = y), colour = "grey70", linewidth = 0.3) +
  geom_line(position = position_dodge(0.3), linewidth = 0.5) +
  geom_pointrange(aes(ymin = lo, ymax = hi), position = position_dodge(0.3), size = 0.2) +
  facet_wrap(~ measure, scales = "free_y", ncol = 3) + scale_colour_manual(values = SCOPE_COL, name = NULL) +
  labs(title = "Arousal and valence of texts about AI over time", x = NULL, y = NULL, caption = cap_cat()) + th +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_fig(p, "10_valence_arousal_by_period", 7.2, 3.6, "Arousal, mean valence and valence toward AI technology by period")

vt <- bind_rows(lapply(target_codes, function(tc) {
  dom <- ai_c & y26 & !is.na(cat_t[[paste0("v_", tc)]])
  v <- west(cat_t, paste0("v_", tc), domain = dom) |> mutate(measure = "valence toward the target")
  a <- west(cat_t, "arousal", domain = dom) |> mutate(measure = "arousal of texts evaluating it")
  s <- west(cat_t, paste0("has_", tc), domain = ai_c & y26) |> mutate(measure = "share of texts about AI evaluating it")
  bind_rows(v, a, s) |> mutate(target = tc)
}))
save_tbl(vt |> mutate(target_label = target_label(target)) |> select(target, target_label, measure, est, se, lo, hi, n),
         "valence_arousal_by_target_2026", "Valence toward each target, arousal of texts evaluating it, and share evaluating it, 2026")
vt_ord <- vt |> filter(measure == "valence toward the target") |> arrange(est) |> pull(target)
vtp <- vt |> filter(measure != "share of texts about AI evaluating it") |>
  mutate(target = factor(target_label(target), target_label(vt_ord)), measure = factor(measure, c("valence toward the target", "arousal of texts evaluating it")))
p <- ggplot(vtp |> filter(n >= MIN_N), aes(est, target)) +
  geom_vline(data = data.frame(measure = factor("valence toward the target", levels(vtp$measure)), x = 0), aes(xintercept = x), colour = "grey70", linewidth = 0.3) +
  geom_pointrange(aes(xmin = lo, xmax = hi), size = 0.25, colour = "#333333") + facet_wrap(~ measure, scales = "free_x") +
  labs(title = "Who is evaluated, how, and how heatedly (2026)", subtitle = sprintf("Targets with %d+ texts", MIN_N), x = NULL, y = NULL,
       caption = cap_cat(" 2026 (Jan-Oct) only.")) + th
save_fig(p, "11_valence_arousal_by_target_2026", 7.2, 4.2, "Valence toward each target and arousal of texts evaluating it, 2026")

scatter_va <- function(d, xcol, title, file, what, caption, label_prefix = "") {
  p <- ggplot(d, aes(.data[[xcol]], arousal)) +
    geom_vline(xintercept = 0, colour = "grey75", linewidth = 0.3) +
    geom_errorbar(aes(ymin = arousal_lo, ymax = arousal_hi), width = 0, colour = "grey60", linewidth = 0.3) +
    geom_errorbar(aes(xmin = .data[[paste0(xcol, "_lo")]], xmax = .data[[paste0(xcol, "_hi")]]), width = 0, orientation = "y",
                  colour = "grey60", linewidth = 0.3) +
    geom_point(aes(size = n), colour = "#0077BB", alpha = 0.85) +
    (if (requireNamespace("ggrepel", quietly = TRUE))
       ggrepel::geom_text_repel(aes(label = paste0(label_prefix, unit)), size = 2.5, min.segment.length = 0.2, seed = 1,
                                segment.colour = "grey60", segment.size = 0.2)
     else geom_text(aes(label = paste0(label_prefix, unit)), size = 2.5, hjust = -0.15, vjust = -0.6)) +
    scale_size_area(max_size = 5, name = "Texts", labels = scales::label_number(scale_cut = scales::cut_short_scale())) +
    scale_x_continuous(expand = expansion(mult = 0.15)) +
    labs(title = title, x = VA_LABEL[xcol], y = "Arousal (0-100)", caption = caption) + th + theme(legend.position = "right")
  save_fig(p, file, 6.6, 4.8, what)
}
wide_va <- function(d, unit_col, ys = c("arousal", "text_valence", "valence_ai_technology"), dom) {
  west(d, ys, unit_col, domain = dom) |> rename(unit = all_of(unit_col)) |>
    select(unit, measure, est, lo, hi, n) |>
    pivot_wider(names_from = measure, values_from = c(est, lo, hi, n), names_glue = "{measure}_{.value}") |>
    rename_with(~ sub("_est$", "", .x)) |> mutate(n = arousal_n)
}
for (lv in list(list("broad", cat_t, ai_c, "broad categories", "12", cap_cat(), ""),
                list("category", cat_t, ai_c, "categories", "13", cap_cat(), ""),
                list("focal_sub", foc, ai_f, "focal subreddits", "14", cap_foc(), "r/"))) {
  w <- wide_va(lv[[2]], lv[[1]], dom = lv[[3]]) |> filter(!is.na(unit), n >= MIN_N)
  save_tbl(w |> rename(!!(if (lv[[1]] == "focal_sub") "subreddit" else lv[[1]]) := unit),
           paste0("valence_arousal_by_", if (lv[[1]] == "focal_sub") "focal_subreddit" else lv[[1]]),
           paste("Mean valence (over targets and toward AI technology) and arousal by", lv[[4]]))
  fn <- if (lv[[1]] == "focal_sub") "subreddit" else lv[[1]]
  scatter_va(w, "text_valence", paste("Valence and arousal by", lv[[4]]), paste0(lv[[5]], "a_valence_arousal_", fn),
             paste("Valence (mean over targets) vs arousal by", lv[[4]]), lv[[6]], lv[[7]])
  scatter_va(w, "valence_ai_technology", paste("Valence toward AI technology and arousal by", lv[[4]]),
             paste0(lv[[5]], "b_valence_ai_technology_arousal_", fn), paste("Valence toward AI technology vs arousal by", lv[[4]]), lv[[6]], lv[[7]])
}

va_cs <- west(foc, c("arousal", "text_valence", "valence_ai_technology", "valence_ai_companies"), c("focal_sub", "period"),
              domain = foc$ai & foc$subreddit %in% CASE_STUDIES) |> filter(focal_sub %in% CASE_STUDIES) |> rename(subreddit = focal_sub) |>
  order_periods()
save_tbl(va_cs |> select(subreddit, period, measure, est, se, lo, hi, n) |> arrange(subreddit, measure, period),
         "valence_arousal_case_studies_by_period", "Arousal and valence (overall, toward AI technology, toward AI companies) by period, three case studies")
p <- ggplot(va_cs |> filter(n >= MIN_N) |> mutate(measure = factor(VA_LABEL[measure], VA_LABEL)),
            aes(period, est, colour = subreddit, group = subreddit)) +
  geom_hline(data = data.frame(measure = factor(VA_LABEL[2:4], VA_LABEL), y = 0), aes(yintercept = y), colour = "grey70", linewidth = 0.3) +
  geom_line(position = position_dodge(0.3), linewidth = 0.5) + geom_pointrange(aes(ymin = lo, ymax = hi), position = position_dodge(0.3), size = 0.2) +
  facet_wrap(~ measure, scales = "free_y", ncol = 2) +
  scale_colour_manual(values = CASE_COL, labels = function(v) paste0("r/", v), name = NULL) +
  labs(title = "Valence and arousal over time in the three case-study communities", x = NULL, y = NULL,
       caption = cap_foc(sprintf(" Periods with %d+ texts.", MIN_N))) + th + theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_fig(p, "15_valence_arousal_case_studies", 7.2, 5.4, "Arousal, valence, valence toward AI technology and AI companies over time, three case studies")

d26 <- cat_t |> filter(ai, period == "2026 (Jan-Oct)")
hist_w <- function(v, w, breaks) { h <- tapply(w, cut(v, breaks, include.lowest = TRUE), sum); h[is.na(h)] <- 0
                                    tibble(bin = names(h), share = as.numeric(h) / sum(w[!is.na(v)])) }
hv <- hist_w(d26$valence_ai_technology, d26$w, seq(-1, 1, 0.1)) |> mutate(mid = seq(-0.95, 0.95, 0.1), measure = VA_LABEL["valence_ai_technology"])
ha <- hist_w(d26$arousal, d26$w, seq(0, 100, 5)) |> mutate(mid = seq(2.5, 97.5, 5), measure = VA_LABEL["arousal"])
save_tbl(bind_rows(hv, ha) |> select(measure, bin, mid, share), "distributions_2026", "Weighted distributions, 2026: valence toward AI technology (bins of 0.1) and arousal (bins of 5)")
p <- ggplot(bind_rows(hv, ha), aes(mid, share)) + geom_col(fill = "#555555") + facet_wrap(~ measure, scales = "free_x") +
  scale_y_continuous(labels = pct) + labs(title = "Distributions in 2026", x = NULL, y = "Share of texts",
                                          caption = cap_cat(sprintf(" 2026 (Jan-Oct): %s texts about AI; valence toward AI technology: %s texts.",
                                                                    format(nrow(d26), big.mark = ","), format(sum(!is.na(d26$valence_ai_technology)), big.mark = ",")))) + th
save_fig(p, "16_distributions_2026", 7.2, 3.2, "Weighted distributions of valence toward AI technology and of arousal, 2026")

bcols <- paste0("b_", gsub(" ", "_", BANDS))
band_tbl <- function(by) west(cat_t, bcols, by, domain = ai_c & !is.na(cat_t$band_ai)) |>
  mutate(band = factor(gsub("_", " ", sub("^b_", "", measure)), BANDS))
bp <- band_tbl("period") |> order_periods()
bb <- band_tbl("broad") |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(bind_rows(bp |> mutate(by = "period", group = as.character(period)), bb |> mutate(by = "broad category", group = as.character(broad))) |>
           select(by, group, band, est, se, lo, hi, n), "valence_ai_technology_bands",
         "Valence toward AI technology in five bands, by period and by broad category")
band_plot <- function(d, ycol, title, file, what) {
  p <- ggplot(d, aes(est, rev_f(.data[[ycol]]), fill = band)) + geom_col(width = 0.7) +
    scale_fill_manual(values = BAND_COL, name = NULL) + scale_x_continuous(labels = pct, expand = c(0, 0)) +
    guides(fill = guide_legend(nrow = 1)) +
    labs(title = title, subtitle = "Texts that evaluate AI technology, by valence band (-1 to -0.6, -0.6 to -0.2, -0.2 to 0.2, 0.2 to 0.6, 0.6 to 1)",
         x = NULL, y = NULL, caption = cap_cat()) + th
  save_fig(p, file, 7.2, 3.4, what)
}
band_plot(bp, "period", "Valence toward AI technology over time", "17_valence_ai_technology_by_period", "Valence toward AI technology in five bands by period")
band_plot(bb, "broad", "Valence toward AI technology by community type", "18_valence_ai_technology_by_broad", "Valence toward AI technology in five bands by broad category")

# --------------------------------------------------------------------------- 3. discrete emotions

ecols <- paste0("e_", emotion_codes)
lab_e <- function(d) d |> mutate(emotion = sub("^e_", "", measure), emotion_label = factor(EMO_LABEL[emotion], EMO_LABEL))
e_all <- scoped(ecols) |> lab_e()
save_tbl(e_all |> filter(scope == "All communities") |> select(emotion, emotion_label, est, se, lo, hi, n), "emotions_overall",
         "Discrete emotions (and none) as shares of texts about AI, all communities (adds to 100%)")
save_tbl(e_all |> select(scope, emotion, emotion_label, est, se, lo, hi, n), "emotions_overall_by_scope", "Discrete emotions, all communities and outside AI communities")
p <- ggplot(e_all, aes(est, rev_f(emotion_label), colour = scope)) +
  geom_pointrange(aes(xmin = lo, xmax = hi), position = position_dodge(width = 0.6), size = 0.25) +
  scale_colour_manual(values = SCOPE_COL, name = NULL) + scale_x_continuous(labels = pct, limits = c(0, NA)) +
  labs(title = "Discrete emotions in texts about AI", subtitle = "Share of texts about AI; one dominant emotion per text, or none",
       x = NULL, y = NULL, caption = cap_cat()) + th
save_fig(p, "19_emotions_overall", 6.4, 4, "Distribution of discrete emotions, all communities vs outside AI communities")
e_per <- west(cat_t, ecols, "period", domain = ai_c) |> lab_e() |> order_periods()
save_tbl(e_per |> select(period, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_period", "Discrete emotions by period, all communities")
p <- heat(e_per, "period", "emotion_label", "Discrete emotions over time, all communities", "Share of texts about AI (%)", cap_cat(grey_note)) +
  scale_y_discrete(limits = rev)
save_fig(p, "20_emotions_by_period", 5.6, 4.2, "Emotion x period heatmap")
e_br <- west(cat_t, ecols, "broad", domain = ai_c & y26) |> lab_e() |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(e_br |> select(broad, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_broad_2026", "Discrete emotions by broad category, 2026")
p <- heat(e_br, "broad", "emotion_label", "Discrete emotions by community type, 2026", "Share of texts about AI (%)",
          cap_cat(paste0(" 2026 (Jan-Oct) only.", grey_note))) + scale_y_discrete(limits = rev)
save_fig(p, "21_emotions_by_broad_2026", 6.2, 4.2, "Emotion x broad category heatmap, 2026")
emo_cols <- setdiff(ecols, "e_none")
e_tg <- bind_rows(lapply(target_codes, function(tc) {
  dom <- ai_c & y26 & cat_t[[paste0("et_", tc)]] %in% 1
  west(cat_t, emo_cols, domain = dom) |> mutate(target = tc)
})) |> lab_e() |> mutate(target_label = target_label(target))
save_tbl(e_tg |> select(target, target_label, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_target_2026",
         "Emotions directed at each target, 2026: of the texts whose emotion is aimed at the target, the share with each emotion")
tg_keep <- e_tg |> group_by(target) |> summarise(n = first(n)) |> filter(n >= MIN_N) |> pull(target)
p <- heat(e_tg |> filter(target %in% tg_keep), "emotion_label", "target_label", "Which emotions are aimed at whom (2026)",
          "Of texts whose emotion is aimed at the target, share with each emotion (%; rows add to 100)", cap_cat(" 2026 (Jan-Oct) only."),
          legend = "Share of texts aimed at the target")
save_fig(p, "22_emotions_by_target_2026", 7.2, 1.9 + 0.3 * length(tg_keep), "Target x emotion heatmap, 2026 (rows: emotion targets)")

# --------------------------------------------------------------------------- 4. topics and affect

ta <- bind_rows(lapply(topic_codes, function(tc) {
  dom <- ai_c & cat_t[[paste0("t_", tc)]] %in% 1
  west(cat_t, c("arousal", "text_valence", "valence_ai_technology", ecols), domain = dom) |> mutate(topic = tc)
})) |> mutate(topic_label = unname(topic_label[topic]))
save_tbl(ta |> select(topic, topic_label, measure, est, se, lo, hi, n), "topics_affect",
         "By topic: mean arousal, mean valence, valence toward AI technology, and each emotion's share")
dom_e <- ta |> filter(grepl("^e_", measure), measure != "e_none") |> group_by(topic, topic_label) |> slice_max(est, n = 1, with_ties = FALSE) |>
  transmute(dominant_emotion = sub("^e_", "", measure), dominant_share = est) |>
  left_join(ta |> filter(measure == "e_none") |> transmute(topic, share_none = est), by = "topic")
save_tbl(dom_e |> ungroup(), "topics_dominant_emotion", "Dominant discrete emotion by topic (excluding none), with the share coded none")
tav <- ta |> filter(measure %in% c("arousal", "valence_ai_technology"), n >= MIN_N) |>
  mutate(measure = factor(VA_LABEL[measure], VA_LABEL[c("valence_ai_technology", "arousal")]))
ta_ord <- tav |> filter(measure == VA_LABEL["valence_ai_technology"]) |> arrange(est) |> pull(topic_label)
p <- ggplot(tav |> mutate(topic_label = factor(topic_label, ta_ord)), aes(est, topic_label)) +
  geom_vline(data = data.frame(measure = factor(VA_LABEL["valence_ai_technology"], levels(tav$measure)), x = 0), aes(xintercept = x),
             colour = "grey70", linewidth = 0.3) +
  geom_pointrange(aes(xmin = lo, xmax = hi), size = 0.22, colour = "#333333") + facet_wrap(~ measure, scales = "free_x") +
  labs(title = "Valence toward AI technology and arousal by topic", x = NULL, y = NULL, caption = cap_cat()) + th
save_fig(p, "23_topics_valence_arousal", 7.2, 6, "Valence toward AI technology and arousal by topic")
te <- ta |> filter(grepl("^e_", measure)) |> lab_e()
p <- heat(te |> mutate(topic_label = factor(topic_label, ord)), "emotion_label", "topic_label", "Emotions by topic",
          "Share of texts about AI with the topic (%; rows add to 100 with none)", cap_cat(grey_note), legend = "Share of the topic's texts")
save_fig(p, "24_topics_emotions", 7.2, 7, "Topic x emotion heatmap")

fl <- west(cat_t, c("seeks_information", "anti_ai_insult"), "broad", domain = ai_c) |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(bind_rows(scoped(c("seeks_information", "anti_ai_insult")) |> rename(group = scope), fl |> rename(group = broad) |> mutate(group = as.character(group))) |>
           select(group, measure, est, se, lo, hi, n), "flags", "Information seeking and anti-AI insults, all communities, outside AI communities and by broad category")

# --------------------------------------------------------------------------- README

reg_d <- bind_rows(lapply(registry, function(r) tibble(file = r[["file"]], what = r[["what"]])))
writeLines(c(sprintf("# Results of the full run: %s", basename(run_dir)), "",
             sprintf("Written %s by `scripts/09_results.R` from `%s`.", format(Sys.time(), "%Y-%m-%d %H:%M"), run_dir), "",
             "Weighted to the population of AI texts with one combined design (focal subreddits by their focal cells, the rest of each",
             "category by its category-tier texts; scripts/full_run_data.R). Shares are of texts about AI; topics can",
             sprintf("overlap. Every table has est, se, 95%% interval (lo, hi) and n (texts in the sample). Heatmap cells under %d texts are grey.", MIN_N), "",
             "| File | What it shows |", "|---|---|", sprintf("| `%s` | %s |", reg_d$file, reg_d$what)),
           file.path(out, "results_index.md"))
cat(sprintf("%d tables and %d figures in %.0f s\n-> %s\n", sum(grepl("^tables", reg_d$file)), sum(grepl("^figures", reg_d$file)),
            as.numeric(difftime(Sys.time(), t0, units = "secs")), out))
