# descriptive_figures.R: descriptive figures for the COMM 5500 paper (one PNG and one CSV each).
#
#   Rscript scripts/descriptive_figures.R        # from the repo folder, or source() it from the .Rproj
#
# Reads   <source_root>/bots/latest/monthly_counts_adjusted.csv    posts, comments, AI matches (bots removed)
#         <source_root>/migration/flairs_by_tier.csv               post flairs, three forums
#         <outputs_root>/issue_counts/latest/issue_monthly.csv     from 01_issue_counts.R
# Writes  <outputs_root>/descriptive_figures/latest/
#
# Packages: install.packages(c("ggplot2", "dplyr", "tidyr", "readr", "scales", "yaml"))

suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(scales); library(yaml)
})

# ---------------------------------------------------------------- settings

START <- "2021-11"; END <- "2026-10"
NOW <- c("2026-01", "2026-10")
CHATGPT <- as.Date("2022-11-30"); ELECTION <- as.Date("2024-11-05")
EXCLUDE <- "mentalhealth"        # bans AI posts, so its near-zero AI share reflects moderation
MIN_USERS <- 250                 # F5d: median active users a month in 2026
FLAIR_QUARTERS <- 4              # M7: number of latest full quarters

# The 17 subreddits in the topic model (02_topics.py)
TOPIC_SUBS <- c("AskReddit", "ChatGPT", "ClaudeAI", "antiai", "aiwars", "accelerate", "technology", "jobs",
                "recruitinghell", "climate", "environment", "politics", "Conservative", "democrats",
                "LateStageCapitalism", "Virginia", "wisconsin")

# Reddit community pages, 18 Nov 2026
SNAPSHOT <- tribble(
  ~subreddit, ~measure,   ~value,
  "antiai",   "members",  426419,
  "antiai",   "visitors", 2300000,
  "ChatGPT",  "members",  11700000,
  "ChatGPT",  "visitors", 2300000)

CAT_COLS <- c("AI communities" = "#882255", "Tech" = "#CC6677", "Work and creative" = "#DDAA33", "Environment" = "#44AA99",
              "Politics: ideological" = "#117733", "Cross-partisan Q&A" = "#88CCEE", "Politics: general" = "#1F4E79",
              "Politics: partisan" = "#4477AA", "State and local" = "#E07B39", "General (comparator)" = "#444444")
GROUP_COLS <- c("AI communities" = "#882255", "Tech" = "#CC6677", "Work and creative" = "#DDAA33", "Environment" = "#44AA99",
                "Politics" = "#1F4E79", "State and local" = "#E07B39", "AskReddit" = "#444444")
FORUM_COLS <- c(antiai = "#882255", accelerate = "#DDAA33", technology = "#4477AA")
PAIR_COLS <- c("r/antiai" = "#882255", "r/ChatGPT" = "#1F4E79")
POLITICS <- c("Politics: general", "Politics: partisan", "Politics: ideological", "Cross-partisan Q&A")

ISSUES <- c(
  national_politics = "Politicians and parties", using_ai = "Using AI as a tool or source",
  data_centers = "Data centers, energy and water", labor_automation = "Jobs and work", job_hunt = "Job hunting",
  economy_capitalism = "Economy and capitalism", ai_images_slop = "Slop and low-quality content",
  military_security = "Military and geopolitics", law_regulation = "Regulation and law",
  ai_companies_models = "AI companies and models", ai_art_entertainment = "AI art, video, music and games",
  claude_coding = "Coding with AI", education = "Education", health_medicine = "Health and medicine",
  companion_chatbots = "AI companions", disability_accessibility = "Disability and accessibility",
  bots_social_media = "Bots and social media", privacy_surveillance = "Privacy and surveillance",
  ai_capabilities = "Capabilities and limits", agi_existential_risk = "AGI and existential risk",
  ai_consciousness = "AI consciousness", pro_anti_debate = "Pro- and anti-AI debate", anti_ai_slurs = "Anti-AI slurs")

cat_label <- function(x) ifelse(x == "General (comparator)", "AskReddit", x)
issue_label <- function(x) ifelse(x %in% names(ISSUES), ISSUES[x], gsub("_", " ", x))
to_group <- function(x) case_when(x %in% POLITICS ~ "Politics", x == "General (comparator)" ~ "AskReddit",
                                  x %in% names(GROUP_COLS) ~ x)

# ---------------------------------------------------------------- paths and data

repo <- if (file.exists("config/paths.yaml")) "." else ".."
cfg <- read_yaml(file.path(repo, "config", "paths.yaml"))
outputs <- if (is.null(cfg$outputs_root)) file.path(repo, "outputs") else cfg$outputs_root
out <- file.path(outputs, "figures", "latest")     # short: Windows paths max out at 260 characters
dir.create(out, recursive = TRUE, showWarnings = FALSE)

counts_path <- file.path(cfg$source_root, "bots", "latest", "monthly_counts_adjusted.csv")
flairs_path <- file.path(cfg$source_root, "migration", "flairs_by_tier.csv")
issues_path <- file.path(outputs, "issue_counts", "latest", "issue_monthly.csv")
if (!file.exists(counts_path)) stop("Not found: ", counts_path)

mc <- read_csv(counts_path, show_col_types = FALSE) |>
  filter(month >= START, month <= END, !subreddit %in% EXCLUDE) |>
  mutate(date = as.Date(paste0(month, "-01")), group = to_group(category))
mc26 <- mc |> filter(month >= NOW[1], month <= NOW[2])

SOURCE <- paste0("Source: Reddit (Arctic Shift archive), ", n_distinct(mc$subreddit), " subreddits, Nov 2021-Oct 2026.")
POLITICS_NOTE <- "Politics combines general, partisan, ideological and cross-partisan Q&A subreddits."

# ---------------------------------------------------------------- helpers

save_fig <- function(p, name, data, w = 9, h = 5.5) {
  ggsave(file.path(out, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
  write_csv(data, file.path(out, paste0(name, ".csv")))
  cat("  ", name, "\n")
}

theme_memo <- function(base = 11) {
  theme_minimal(base_size = base) +
    theme(plot.title = element_text(face = "bold", size = base + 1.5), plot.subtitle = element_text(colour = "grey30"),
          plot.caption = element_text(colour = "grey45", size = base - 3, hjust = 0),
          plot.title.position = "plot", plot.caption.position = "plot",
          axis.line = element_line(colour = "black", linewidth = 0.4),
          axis.ticks = element_line(colour = "black", linewidth = 0.4), axis.text = element_text(colour = "grey15"),
          panel.grid = element_blank(), strip.text = element_text(face = "bold", hjust = 0),
          plot.margin = margin(6, 24, 6, 6))
}

wrap <- function(..., width = 150) paste(strwrap(paste(...), width), collapse = "\n")
pct_lab <- function(x) paste0(x, "%")
pct1 <- function(x) ifelse(x >= 9.95, sprintf("%.0f", x), sprintf("%.1f", x))
short_lab <- function(x) case_when(abs(x) >= 1e6 ~ paste0(round(x / 1e6, 1), "M"),
                                   abs(x) >= 1e3 ~ paste0(round(x / 1e3, 1), "k"), TRUE ~ as.character(x))

x_months <- function() scale_x_date(breaks = seq(as.Date("2022-01-01"), as.Date("2026-07-01"), by = "6 months"),
                                    labels = \(d) format(d, "%b\n%Y"), expand = expansion(mult = 0.01))
y_linear <- function(top, labels = comma) {
  b <- pretty(c(0, top)); scale_y_continuous(breaks = b, limits = range(b), labels = labels, expand = c(0, 0))
}
x_linear <- function(top, labels = comma) {
  b <- pretty(c(0, top)); scale_x_continuous(breaks = b, limits = range(b), labels = labels, expand = c(0, 0))
}
y_log <- function(v, labels) {                   # 1-3-10 grid
  g <- sort(as.vector(outer(c(1, 3), 10^(-4:9))))
  g <- g[g >= max(g[g <= min(v)]) & g <= min(g[g >= max(v)])]
  scale_y_log10(breaks = g, limits = range(g), labels = labels, expand = c(0, 0))
}
fill_cat <- function() scale_fill_manual(values = CAT_COLS, breaks = names(CAT_COLS), labels = cat_label, name = NULL)

events <- function() list(
  geom_vline(xintercept = c(CHATGPT, ELECTION), linetype = "dashed", colour = "grey55", linewidth = 0.4),
  annotate("text", x = CHATGPT, y = Inf, label = " ChatGPT released", hjust = 0, vjust = 1.5, size = 3, colour = "grey35"),
  annotate("text", x = ELECTION, y = Inf, label = " 2024 election", hjust = 0, vjust = 1.5, size = 3, colour = "grey35"))

# 3-month trailing average of `value` within `key`
smooth <- function(d, key, value) d |> arrange(.data[[key]], date) |> group_by(.data[[key]]) |>
  mutate(v = rowMeans(cbind(.data[[value]], lag(.data[[value]]), lag(.data[[value]], 2)), na.rm = TRUE)) |> ungroup()

sum_counts <- function(d, key) d |> filter(!is.na(.data[[key]])) |> group_by(across(all_of(c(key, "month", "date")))) |>
  summarise(across(c(submissions, comments, ai_submissions, ai_comments, ai_comments_outside_ai_threads,
                     data_centre_submissions, data_centre_comments), \(x) sum(x, na.rm = TRUE)), .groups = "drop") |>
  mutate(ai_post_pct = 100 * ai_submissions / submissions, ai_com_pct = 100 * ai_comments / comments,
         outside_pct = 100 * ai_comments_outside_ai_threads / comments,
         dc_per_100k = 1e5 * (data_centre_submissions + data_centre_comments) / (submissions + comments))
by_group <- sum_counts(mc, "group")
by_cat <- sum_counts(mc, "category")

cat("Figures ->", out, "\n")

# ---------------------------------------------------------------- F1 treemaps

squarify <- function(values, x, y, w, h) {       # Bruls, Huizing and van Wijk (2000); values largest first
  v <- values / sum(values) * w * h
  res <- matrix(NA_real_, length(v), 4); i <- 1
  worst <- function(row, side) { s <- sum(row); max(side^2 * max(row) / s^2, s^2 / (side^2 * min(row))) }
  while (i <= length(v)) {
    side <- min(w, h); row <- v[i]; j <- i + 1
    while (j <= length(v) && worst(c(row, v[j]), side) <= worst(row, side)) { row <- c(row, v[j]); j <- j + 1 }
    k <- seq_along(row); start <- c(0, cumsum(row)[-length(row)])
    if (w >= h) {
      t <- sum(row) / h; res[i + k - 1, ] <- cbind(x, y + start / t, t, row / t); x <- x + t; w <- w - t
    } else {
      t <- sum(row) / w; res[i + k - 1, ] <- cbind(x + start / t, y, row / t, t); y <- y + t; h <- h - t
    }
    i <- j
  }
  setNames(as.data.frame(res), c("x", "y", "w", "h"))
}

f1 <- mc26 |> group_by(subreddit, category) |>
  summarise(items = sum(comments + submissions), ai_items = sum(ai_comments + ai_submissions), .groups = "drop") |>
  mutate(ai_set = ifelse(category == "AI communities", items, ai_items))

treemap_fig <- function(d, measure, title, what, name, note = "") {
  W <- 100; H <- 58; px <- W / 900; py <- H / 547          # tile units per point of text
  d <- d |> mutate(value = .data[[measure]]) |> filter(value > 0)
  cats <- d |> group_by(category) |> summarise(value = sum(value)) |> arrange(desc(value))
  cats <- bind_cols(cats, squarify(cats$value, 0, 0, W, H))
  tiles <- bind_rows(lapply(seq_len(nrow(cats)), \(i) {
    t <- d |> filter(category == cats$category[i]) |> arrange(desc(value)) |> select(category, subreddit, value)
    bind_cols(t, squarify(t$value, cats$x[i], cats$y[i], cats$w[i], cats$h[i]))
  })) |> mutate(
    lab = paste0("r/", subreddit),
    size = case_when(w > nchar(lab) * 4.7 * px + 1 & h > 22 * py ~ 8.5, w > nchar(lab) * 3.6 * px + 0.8 & h > 9 * py ~ 6.5),
    text = ifelse(h > 2.6 * size * py, paste0(lab, "\n", short_lab(value)), lab),
    colour = ifelse(category %in% c("Work and creative", "Cross-partisan Q&A"), "grey10", "white"))
  share <- 100 * cats$value / sum(cats$value)
  p <- ggplot() +
    geom_rect(data = tiles, aes(xmin = x, xmax = x + w, ymin = y, ymax = y + h, fill = category), colour = "white", linewidth = 0.25) +
    geom_rect(data = cats, aes(xmin = x, xmax = x + w, ymin = y, ymax = y + h), fill = NA, colour = "white", linewidth = 1.6) +
    geom_text(data = filter(tiles, !is.na(size)), aes(x + 0.5, y + 0.6, label = text, size = size / .pt, colour = colour),
              hjust = 0, vjust = 1, lineheight = 0.9) +
    scale_size_identity() + scale_colour_identity() +
    scale_fill_manual(values = CAT_COLS, breaks = cats$category, name = NULL,
                      labels = paste0(cat_label(cats$category), "  ", ifelse(share < 0.05, "<0.1", sprintf("%.1f", share)), "%")) +
    scale_y_reverse(expand = c(0, 0)) + scale_x_continuous(expand = c(0, 0)) +
    labs(title = title, subtitle = paste0("Area = ", what, ", Jan-Oct 2026. Legend = share of total."), caption = wrap(SOURCE, note)) +
    theme_void(base_size = 10) +
    theme(plot.title = element_text(face = "bold", size = 12.5), plot.subtitle = element_text(colour = "grey30"),
          plot.caption = element_text(colour = "grey45", size = 7.5, hjust = 0), plot.margin = margin(12, 12, 12, 12),
          plot.title.position = "plot", plot.caption.position = "plot")
  save_fig(p, name, tiles |> select(category, subreddit, value), w = 14.8, h = 8.5)
}
treemap_fig(f1, "items", "Subreddits in the dataset, by community type", "posts and comments", "F1a_dataset_treemap")
treemap_fig(f1, "ai_set", "Where AI is discussed, by subreddit", "AI posts and comments", "F1b_ai_matches_treemap",
            "All posts and comments in AI communities; keyword matches elsewhere.")
treemap_fig(filter(f1, category != "AI communities"), "ai_items", "Where AI is discussed outside the AI communities, by subreddit",
            "AI-matched posts and comments", "F1c_ai_matches_treemap_non_ai_subreddits")

# ---------------------------------------------------------------- F2-F4 activity and AI share

group_lines <- function(d, title, subtitle, log = FALSE) {
  d <- d |> filter(!is.na(v), !log | v > 0) |> mutate(group = factor(group, levels = names(GROUP_COLS)))
  ggplot(d, aes(date, v, colour = group, linetype = group)) + events() + geom_line(linewidth = 0.9) +
    scale_colour_manual(values = GROUP_COLS, name = NULL) +
    scale_linetype_manual(values = ifelse(names(GROUP_COLS) == "AskReddit", "22", "solid") |> setNames(names(GROUP_COLS)), name = NULL) +
    x_months() + (if (log) y_log(d$v, short_lab) else y_linear(max(d$v), pct_lab)) +
    labs(title = title, subtitle = subtitle, x = NULL, y = NULL, caption = paste(SOURCE, POLITICS_NOTE)) + theme_memo()
}
tidy_lines <- function(d, ...) d |> select(group, month, ..., avg_3m = v)

f2b <- by_group |> smooth("group", "comments")
f2 <- f2b |> filter(group %in% c("AI communities", "Politics", "State and local", "AskReddit"))
save_fig(group_lines(f2, "Comments per month, by community type", "3-month average, log scale", log = TRUE),
         "F2_comments_by_type", tidy_lines(f2, comments))
save_fig(group_lines(f2b, "Comments per month, by community type", "3-month average, log scale", log = TRUE),
         "F2b_comments_by_type_all", tidy_lines(f2b, comments))

outside_ai <- by_group |> filter(group %in% c("Work and creative", "Environment", "Politics", "State and local", "AskReddit"))
f3a <- outside_ai |> smooth("group", "ai_post_pct")
f3b <- outside_ai |> smooth("group", "ai_com_pct")
f3 <- bind_rows("Posts" = f3a, "Comments" = f3b, .id = "measure") |> mutate(measure = factor(measure, c("Posts", "Comments")))
f4 <- outside_ai |> smooth("group", "outside_pct")
save_fig(group_lines(f3, "Share of posts and comments that mention AI, by community type", "3-month average") +
           facet_wrap(~measure) + theme(panel.spacing = unit(18, "pt")),
         "F3_ai_share_posts_and_comments", tidy_lines(f3, measure), w = 12)
save_fig(group_lines(f3a, "Share of posts that mention AI, by community type", "% of posts, 3-month average"),
         "F3a_ai_share_of_posts", tidy_lines(f3a, ai_submissions, submissions, ai_post_pct))
save_fig(group_lines(f3b, "Share of comments that mention AI, by community type", "% of comments, 3-month average"),
         "F3b_ai_share_of_comments", tidy_lines(f3b, ai_comments, comments, ai_com_pct))
save_fig(group_lines(f4, "Share of comments that mention AI in threads not about AI, by community type", "% of all comments, 3-month average"),
         "F4_ai_in_non_ai_threads", tidy_lines(f4, ai_comments_outside_ai_threads, comments, outside_pct))

# ---------------------------------------------------------------- F5 data centers

f5a <- by_cat |> filter(category %in% c("State and local", "Environment", "General (comparator)", POLITICS)) |>
  smooth("category", "dc_per_100k") |> mutate(category = factor(category, levels = names(CAT_COLS)))
p <- ggplot(f5a, aes(date, v, colour = category, linetype = category == "General (comparator)")) + events() +
  geom_line(linewidth = 0.9) +
  scale_linetype_manual(values = c(`FALSE` = "solid", `TRUE` = "22"), guide = "none") +
  scale_colour_manual(values = CAT_COLS, labels = cat_label, name = NULL) +
  x_months() + y_linear(max(f5a$v, na.rm = TRUE)) +
  labs(title = "Data center mentions, by community type", subtitle = "Per 100,000 posts and comments, 3-month average",
       x = NULL, y = NULL, caption = SOURCE) + theme_memo()
save_fig(p, "F5a_data_centers_by_type", f5a |> select(category, month, dc_per_100k, avg_3m = v))

dc26 <- mc26 |> group_by(subreddit, category, community_type) |>
  summarise(dc = sum(data_centre_comments + data_centre_submissions), items = sum(comments + submissions),
            users = median(authors), .groups = "drop") |> mutate(per_100k = 1e5 * dc / items)
states <- dc26 |> filter(category == "State and local", community_type == "Local (state)")
cities <- dc26 |> filter(category == "State and local", community_type != "Local (state)")

dc_bars <- function(d, title, name, note = "", avg = NULL) {
  d <- d |> mutate(sub = reorder(paste0("r/", subreddit), per_100k))
  p <- ggplot(d, aes(per_100k, sub, fill = category)) + geom_col(width = 0.7) +
    geom_text(aes(label = comma(round(per_100k))), hjust = -0.15, size = 3.2, colour = "grey25") +
    fill_cat() + x_linear(1.12 * max(d$per_100k, avg)) +
    labs(title = title, subtitle = "Per 100,000 posts and comments", x = NULL, y = NULL, caption = wrap(SOURCE, note, width = 120)) +
    theme_memo() + theme(legend.position = if (n_distinct(d$category) > 1) "top" else "none", legend.justification = "left")
  if (!is.null(avg)) p <- p + geom_vline(xintercept = avg, linetype = "22", colour = "grey30", linewidth = 0.6) +
    annotate("text", x = avg, y = nrow(d) + 0.75, label = paste("State average:", comma(round(avg))),
             hjust = -0.04, vjust = 0, size = 3.2, colour = "grey25") +
    scale_y_discrete(expand = expansion(add = c(0.6, 1.3))) + coord_cartesian(clip = "off")
  save_fig(p, name, d |> arrange(desc(per_100k)) |> select(subreddit, category, dc, items, per_100k), w = 8.5, h = max(4.5, 2 + 0.22 * nrow(d)))
}
STATE_NOTE <- "State average: 50 states and DC, each subreddit counted once."
dc_bars(slice_max(states, per_100k, n = 10), "Data center mentions in state subreddits, Jan-Oct 2026: top 10",
        "F5b_data_centers_states_2026_top10", STATE_NOTE, mean(states$per_100k))
dc_bars(cities, "Data center mentions in local subreddits, Jan-Oct 2026", "F5c_data_centers_local_2026", STATE_NOTE, mean(states$per_100k))
dc_bars(filter(dc26, category %in% POLITICS, users >= MIN_USERS), "Data center mentions in political subreddits, Jan-Oct 2026",
        "F5d_data_centers_political_2026", paste("Subreddits with at least", MIN_USERS, "active users a month."))

# ---------------------------------------------------------------- F6 r/antiai and other AI subreddits

focus <- c(antiai = "#882255", ChatGPT = "#1F4E79", ClaudeAI = "#E69F00", singularity = "#009E73", OpenAI = "#56B4E9",
           aiwars = "#CC79A7", aislop = "#999933")
f6 <- mc |> filter(subreddit %in% names(focus)) |> mutate(sub = factor(paste0("r/", subreddit), paste0("r/", names(focus))))
p <- ggplot(f6, aes(date, authors, colour = sub, linewidth = subreddit %in% c("antiai", "ChatGPT"))) + events() + geom_line() +
  scale_linewidth_manual(values = c(`TRUE` = 1.3, `FALSE` = 0.7), guide = "none") +
  scale_colour_manual(values = setNames(focus, paste0("r/", names(focus))), name = NULL) +
  x_months() + y_linear(1.1 * max(f6$authors), short_lab) +
  labs(title = "Active users per month in selected AI subreddits", subtitle = "Users who posted or commented that month",
       x = NULL, y = NULL, caption = SOURCE) + theme_memo()
save_fig(p, "F6a_ai_subreddits_active_users", f6 |> select(subreddit, month, active_users = authors))

PANELS <- c(members = "Members, 18 Nov 2026", visitors = "Weekly visitors, 18 Nov 2026", active = "Active users, Oct 2026")
snap <- bind_rows(SNAPSHOT, mc |> filter(subreddit %in% c("antiai", "ChatGPT"), month == "2026-10") |>
                    transmute(subreddit, measure = "active", value = authors)) |>
  mutate(sub = factor(paste0("r/", subreddit), names(PAIR_COLS)), panel = factor(PANELS[measure], PANELS))
pair_bars <- function(d, title) ggplot(d, aes(sub, value, fill = sub)) + geom_col(width = 0.55) +
  geom_text(aes(label = short_lab(value)), vjust = -0.5, size = 3.5) +
  scale_fill_manual(values = PAIR_COLS, guide = "none") +
  scale_y_continuous(labels = short_lab, limits = c(0, NA), expand = expansion(mult = c(0, 0.12))) +
  labs(title = title, x = NULL, y = NULL, caption = "Source: Reddit community pages; Arctic Shift archive (active users).") + theme_memo()
save_fig(pair_bars(snap, "r/antiai and r/ChatGPT: members, weekly visitors and active users") + facet_wrap(~panel, scales = "free_y") +
           theme(panel.spacing = unit(22, "pt")), "F6b_antiai_vs_chatgpt_panel", snap |> select(subreddit, measure, value), w = 11, h = 4.8)
for (f in list(c("members", "F6c_members"), c("visitors", "F6d_weekly_visitors"), c("active", "F6e_active_users"))) {
  d <- snap |> filter(measure == f[1])
  save_fig(pair_bars(d, PANELS[[f[1]]]), f[2], d |> select(subreddit, measure, value), w = 5, h = 4.5)
}

# ---------------------------------------------------------------- F7-F8 issues (01_issue_counts.R)

if (file.exists(issues_path)) {
  TOTAL <- "(all texts)"; NONE <- "(no category)"
  iss <- read_csv(issues_path, show_col_types = FALSE) |>
    filter(month >= START, month <= END, !subreddit %in% EXCLUDE) |> mutate(n = posts + comments, group = to_group(category))
  whole <- sort(unique(iss$subreddit[iss$scope == "whole"]))
  ISSUE_NOTE <- paste0("AI texts: posts and comments matching the AI keywords",
                       if (length(whole)) paste0("; all posts and comments in r/", paste(whole, collapse = ", r/")), ".",
                       " A text can mention several issues.")

  # Share of AI texts mentioning each issue, by `key`
  issue_share <- function(d, key) d |> filter(!is.na(.data[[key]])) |> group_by(key = .data[[key]], issue) |>
    summarise(n = sum(n), .groups = "drop") |> complete(key, issue, fill = list(n = 0)) |>
    group_by(key) |> mutate(ai_texts = n[issue == TOTAL], pct = 100 * n / ai_texts) |> ungroup() |>
    filter(!issue %in% c(TOTAL, NONE)) |> mutate(label = issue_label(issue))
  heatmap <- function(d, title, subtitle, note = "") ggplot(d, aes(key, label, fill = pct)) +
    geom_tile(colour = "white", linewidth = 0.6) +
    geom_text(aes(label = pct1(pct), colour = pct > 0.55 * max(pct)), size = 3) +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), guide = "none") +
    scale_fill_gradient(low = "#F3F6FA", high = "#1F4E79", limits = c(0, NA), labels = pct_lab, name = "% of AI\ntexts") +
    scale_x_discrete(position = "top") +
    labs(title = title, subtitle = subtitle, x = NULL, y = NULL, caption = wrap(SOURCE, ISSUE_NOTE, note)) +
    theme_memo(10) + theme(axis.line = element_blank(), axis.ticks = element_blank())

  # F7a: top 15 issues in the topic model's 17 subreddits
  f7a <- iss |> filter(subreddit %in% TOPIC_SUBS) |> issue_share("subreddit")
  top15 <- f7a |> group_by(issue, label) |> summarise(pct = mean(pct), .groups = "drop") |>
    slice_max(pct, n = 15, with_ties = FALSE) |> mutate(label = reorder(label, pct))
  p <- ggplot(top15, aes(pct, label)) + geom_col(width = 0.7, fill = "#1F4E79") +
    geom_text(aes(label = paste0(pct1(pct), "%")), hjust = -0.15, size = 3.2, colour = "grey25") +
    x_linear(1.1 * max(top15$pct), pct_lab) +
    labs(title = "Top 15 issues in AI discussions across subreddits, Nov 2021-Oct 2026",
         subtitle = "% of AI texts mentioning each issue: average of the 17 topic-model subreddits, each counted once",
         x = NULL, y = NULL, caption = wrap(SOURCE, ISSUE_NOTE, width = 120)) + theme_memo()
  save_fig(p, "F7a_issues_top15", top15 |> arrange(desc(pct)), w = 9, h = 6)
  f7a <- f7a |> filter(issue %in% top15$issue) |>
    mutate(label = factor(label, levels(top15$label)), key = factor(paste0("r/", key), paste0("r/", TOPIC_SUBS)))
  save_fig(heatmap(f7a, "Top 15 issues in AI discussions, by subreddit, Nov 2021-Oct 2026",
                   "% of each subreddit's AI texts mentioning each issue; the 17 topic-model subreddits") +
             scale_x_discrete(position = "bottom") + theme(axis.text.x = element_text(angle = 40, hjust = 1, vjust = 1)),
           "F7a_issues_top15_by_subreddit", f7a |> select(subreddit = key, issue, label, n, ai_texts, pct), w = 13, h = 7)

  # F7b, F7c: issues by community type and period
  PERIODS <- c("Before ChatGPT\n(Nov 2021-\nNov 2022)", "Dec 2022-\n2024", "2025", "2026\n(Jan-Oct)")
  POL_ALL <- "Politics (all political subreddits)"
  F7B <- c("Politics: general", "Politics: partisan", "Cross-partisan Q&A", "State and local", "Work and creative", "Environment")
  F7C <- c(POL_ALL, "Work and creative", "Environment", "State and local")
  f7 <- bind_rows(iss |> filter(category %in% F7B), iss |> filter(category %in% POLITICS) |> mutate(category = POL_ALL)) |>
    mutate(period = cut(match(substr(month, 1, 4), 2021:2026) + (month == "2022-12"), c(0, 2, 4, 5, 6), PERIODS)) |>
    group_by(category, period, issue) |> summarise(n = sum(n), .groups = "drop")
  base <- f7 |> filter(issue %in% c(TOTAL, NONE)) |> pivot_wider(names_from = issue, values_from = n, values_fill = 0) |>
    rename(ai_texts = all_of(TOTAL), no_issue = all_of(NONE))
  f7 <- f7 |> filter(!issue %in% c(TOTAL, NONE)) |> left_join(base, by = c("category", "period"))

  # 10 colored issues: each group's top issue in 2026, then the highest on average
  now <- f7 |> filter(period == PERIODS[4])
  tops <- now |> group_by(category) |> slice_max(n, n = 1, with_ties = FALSE) |> ungroup() |> select(category, top = issue)
  ranked <- now |> filter(category %in% F7B) |> group_by(issue) |> summarise(s = sum(n / ai_texts)) |> arrange(desc(s))
  keep <- head(unique(c(tops$top, ranked$issue)), 10)
  PALETTE <- c("#5B7FA6", "#D8B26E", "#6FA58C", "#C397B0", "#9DBFD8", "#C98B6B", "#A89A7C", "#8F7391", "#B9C47A", "#E39A8C")
  issue_cols <- c(setNames(PALETTE[seq_along(keep)], issue_label(keep)), "Other issues" = "grey86")
  light <- names(issue_cols)[colSums(col2rgb(issue_cols) * c(0.299, 0.587, 0.114)) > 165]       # dark text on these

  f7 <- f7 |> mutate(issue = ifelse(issue %in% keep, issue, "Other issues")) |>
    group_by(category, period, issue, ai_texts, no_issue) |> summarise(n = sum(n), .groups = "drop") |>
    left_join(tops, by = "category") |>
    arrange(category, period, issue != top, issue == "Other issues", match(issue, keep)) |>      # top issue at the bottom
    group_by(category, period) |> mutate(share = 100 * n / sum(n), ymax = cumsum(share), ymin = ymax - share) |> ungroup() |>
    mutate(is_top = issue == top, x = as.integer(period),
           issue = factor(ifelse(issue == "Other issues", issue, issue_label(issue)), names(issue_cols)))

  issue_bars <- function(cats, name, nrow, w, h, legend = "right") {
    d <- f7 |> filter(category %in% cats) |> mutate(category = factor(category, cats))
    notes <- d |> distinct(category, x, ai_texts, no_issue) |>
      mutate(note = paste0("n = ", comma(ai_texts), "\nno issue: ", round(100 * no_issue / ai_texts), "%"))
    p <- ggplot(d) +
      geom_rect(aes(xmin = x - 0.38, xmax = x + 0.38, ymin = ymin, ymax = ymax, fill = issue), colour = "white", linewidth = 0.25) +
      geom_rect(data = filter(d, is_top), aes(xmin = x - 0.38, xmax = x + 0.38, ymin = ymin, ymax = ymax),
                fill = NA, colour = "black", linewidth = 0.5) +
      geom_text(data = filter(d, share >= 5), aes(x, (ymin + ymax) / 2, label = paste0(round(share), "%"), colour = issue %in% light),
                size = 2.5, fontface = "bold") +
      geom_text(data = notes, aes(x, 101.5, label = note), vjust = 0, size = 2.4, colour = "grey30", lineheight = 0.9) +
      facet_wrap(~category, nrow = nrow) +
      scale_colour_manual(values = c(`TRUE` = "grey15", `FALSE` = "white"), guide = "none") +
      scale_fill_manual(values = issue_cols, name = NULL, drop = FALSE) +
      scale_x_continuous(breaks = 1:4, labels = PERIODS, expand = expansion(add = 0.5)) +
      scale_y_continuous(breaks = seq(0, 100, 25), limits = c(0, 100), oob = oob_keep, labels = pct_lab, expand = c(0, 0)) +
      coord_cartesian(clip = "off") +
      labs(title = "Issues mentioned in AI discussions, by community type and period",
           subtitle = "Share of issue mentions; 10 most mentioned issues in color. Outlined: the group's top issue in 2026.",
           x = NULL, y = NULL, caption = paste(SOURCE, "A text can mention several issues. No issue: texts mentioning none.")) +
      theme_memo(10) + theme(legend.position = legend, panel.spacing = unit(16, "pt"), axis.text.x = element_text(size = 8, lineheight = 0.9),
                             strip.text = element_text(size = 10.5, margin = margin(b = 30)))
    if (legend == "bottom") p <- p + guides(fill = guide_legend(nrow = 2, byrow = TRUE))
    save_fig(p, name, d |> transmute(category, period = gsub("\n", " ", period), issue, mentions = n, share, ai_texts, no_issue), w = w, h = h)
  }
  issue_bars(F7B, "F7b_issues_by_type", nrow = 2, w = 14, h = 10)
  issue_bars(F7C, "F7c_issues_four_groups", nrow = 1, w = 17, h = 7.5, legend = "bottom")

  # F7d: every issue by community type, 2026
  iss26 <- iss |> filter(month >= NOW[1], month <= NOW[2])
  f7d <- issue_share(iss26, "group") |>
    mutate(label = reorder(label, n, sum), group = factor(key, names(GROUP_COLS))) |> arrange(group) |>
    mutate(key = paste0(group, "\n(n = ", short_lab(ai_texts), ")"), key = factor(key, unique(key)))
  save_fig(heatmap(f7d, "Issues mentioned in AI discussions, by community type, Jan-Oct 2026", "% of AI texts mentioning each issue", POLITICS_NOTE),
           "F7d_issues_heatmap_by_type", f7d |> select(group, issue, label, n, ai_texts, pct), w = 10.5, h = 8.5)

  # F8a: at least one issue vs none, 2026
  f8a <- iss26 |> filter(issue %in% c(TOTAL, NONE), !is.na(group), group != "Tech") |> group_by(group, issue) |>
    summarise(n = sum(n), .groups = "drop") |> pivot_wider(names_from = issue, values_from = n, values_fill = 0) |>
    transmute(group = factor(group, rev(names(GROUP_COLS))), ai_texts = .data[[TOTAL]], none = .data[[NONE]], issue = ai_texts - none) |>
    pivot_longer(c(issue, none), names_to = "part", values_to = "n") |> mutate(pct = 100 * n / ai_texts, part = factor(part, c("none", "issue")))
  p <- ggplot(f8a, aes(pct, group, fill = group, alpha = part)) + geom_col(width = 0.65, colour = "white") +
    geom_text(aes(label = paste0(round(pct), "%"), colour = part, group = part), alpha = 1,
              position = position_stack(vjust = 0.5), size = 3.6, fontface = "bold") +
    scale_fill_manual(values = GROUP_COLS, guide = "none") + scale_alpha_manual(values = c(issue = 1, none = 0.4), guide = "none") +
    scale_colour_manual(values = c(issue = "white", none = "grey15"), guide = "none") +
    scale_x_continuous(labels = pct_lab, expand = c(0, 0)) +
    labs(title = "Issue content in AI discussions, by community type, Jan-Oct 2026",
         subtitle = paste0("Darker: mentions at least one of ", n_distinct(f7d$issue), " issues. Lighter: no clear issue content."),
         x = NULL, y = NULL, caption = wrap(SOURCE, ISSUE_NOTE, POLITICS_NOTE, width = 130)) + theme_memo()
  save_fig(p, "F8a_issue_content_by_type", f8a, w = 9.5, h = 4.8)
} else cat("  F7, F8 skipped: run 01_issue_counts.R (", issues_path, "not found )\n")

# ---------------------------------------------------------------- F9 bots and templates removed

f9a <- mc |> group_by(subreddit, category) |> summarise(bot = sum(bot_comments), all = bot + sum(comments), .groups = "drop") |>
  mutate(pct = 100 * bot / all) |> filter(bot >= 1000) |> slice_max(pct, n = 20, with_ties = FALSE) |>
  mutate(sub = reorder(paste0("r/", subreddit), pct))
p <- ggplot(f9a, aes(pct, sub, fill = category)) + geom_col(width = 0.7) +
  geom_text(aes(label = paste0(short_lab(bot), " of ", short_lab(all))), hjust = -0.08, size = 2.9, colour = "grey25") +
  fill_cat() + x_linear(1.25 * max(f9a$pct), pct_lab) +
  labs(title = "Comments by bot accounts, by subreddit, Nov 2021-Oct 2026", x = NULL, y = NULL,
       subtitle = "Left out of all counts. Top 20 by share (at least 1,000 bot comments)",
       caption = paste(SOURCE, "Bot accounts: AutoModerator and usernames ending in 'bot'.")) +
  theme_memo() + theme(legend.position = "top", legend.justification = "left")
save_fig(p, "F9a_bot_accounts_by_subreddit", f9a |> select(category, subreddit, bot, all, pct), w = 10, h = 6.5)

f9b <- mc |> group_by(subreddit, category) |>
  summarise(templates = sum(bot_ai_comments + bot_ai_posts), ai = sum(ai_comments + ai_submissions), .groups = "drop") |>
  mutate(pct = 100 * templates / (templates + ai)) |> slice_max(templates, n = 15, with_ties = FALSE) |>
  mutate(sub = reorder(paste0("r/", subreddit), templates))
p <- ggplot(f9b, aes(templates, sub, fill = category)) + geom_col(width = 0.7) +
  geom_text(aes(label = paste0(short_lab(templates), " (", round(pct, 1), "% of AI matches)")), hjust = -0.05, size = 2.9, colour = "grey25") +
  fill_cat() + x_linear(1.4 * max(f9b$templates), short_lab) +
  labs(title = "AI-matched template texts removed, by subreddit, Nov 2021-Oct 2026", x = NULL, y = NULL,
       subtitle = "Moderator templates and long texts repeated 25+ times, from ordinary accounts. Top 15", caption = SOURCE) +
  theme_memo() + theme(legend.position = "top", legend.justification = "left")
save_fig(p, "F9b_templates_by_subreddit", f9b |> select(category, subreddit, templates, ai, pct), w = 10, h = 6)

# ---------------------------------------------------------------- M7 post flairs

if (file.exists(flairs_path)) {
  flairs <- read_csv(flairs_path, show_col_types = FALSE) |> mutate(forum = tolower(forum)) |>
    filter(!quarter %in% c("2021Q4", "2026Q4"))          # partial quarters
  MEASURES <- c("Posts", "Comments", "Users")
  flair_bars <- function(d, forum, what, qs, facet = FALSE) {
    ggplot(d, aes(share, flair)) + geom_col(width = 0.75, fill = FORUM_COLS[[forum]]) +
      geom_text(aes(label = paste0(pct1(share), "%")), hjust = -0.15, size = 2.9, colour = "grey25") +
      (if (facet) facet_wrap(~measure)) +
      scale_x_continuous(labels = pct_lab, expand = expansion(mult = c(0, 0.15))) +
      labs(title = sprintf("r/%s: %s by post flair", forum, what), subtitle = paste("% of total,", qs), x = NULL, y = NULL,
           caption = wrap(SOURCE, "Users count once per flair and quarter.", width = 120)) +
      theme_memo(10) + theme(panel.spacing = unit(16, "pt"))
  }
  for (f in names(FORUM_COLS)) {
    qs <- tail(sort(unique(flairs$quarter[flairs$forum == f])), FLAIR_QUARTERS)
    d <- flairs |> filter(forum == f, quarter %in% qs) |> group_by(flair) |>        # all tiers together
      summarise(Posts = sum(posts, na.rm = TRUE), Comments = sum(comments, na.rm = TRUE), Users = sum(users, na.rm = TRUE)) |>
      pivot_longer(all_of(MEASURES), names_to = "measure", values_to = "n") |>
      group_by(measure) |> mutate(share = 100 * n / sum(n)) |> ungroup() |> mutate(measure = factor(measure, MEASURES))
    if (!nrow(d)) next
    qs <- paste(unique(range(qs)), collapse = " to ")
    by_comments <- d |> filter(measure == "Comments") |> arrange(n) |> pull(flair)
    save_fig(flair_bars(mutate(d, flair = factor(flair, by_comments)), f, "posts, comments and users", qs, facet = TRUE),
             paste0("M7_flairs_", f), d, w = 13, h = 6)
    for (m in MEASURES) {
      dm <- d |> filter(measure == m) |> mutate(flair = reorder(flair, n))
      save_fig(flair_bars(dm, f, tolower(m), qs), paste0("M7_flairs_", f, "_", tolower(m)), dm, w = 8, h = 5.5)
    }
  }
} else cat("  M7 skipped:", flairs_path, "not found\n")
