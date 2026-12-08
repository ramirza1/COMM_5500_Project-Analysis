# 01_issue_counts.R (Analysis #1 of 3)
# This script uses keyword counts to map which issues are spoken about on Reddit

# Open the R project and run this script.

# Packages: install.packages(c("dplyr", "tidyr", "readr", "ggplot2", "scales", "jsonlite"))

# Input data: `texts_sample.csv` (sample data corpus for this run - contains corresponding results from full run); `issues.csv` (keyword-issue map), issue_monthly.csv (results from this run)
# Output data: Tables and graphs for top 15 issues, top 15 issues by subreddit,
# top issues for selected community types (political subreddits, state and local, work and creative, environment)
# heatmap of issues x community type
# # of texts with issue content vs no clear issue content
# (i.e., whether the text contained at least one term that maps to an issue)

# Load libraries
library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(scales)
library(jsonlite)


data_dir <- "data/issues" # set input data directory
out <- "outputs/issues" # set output data directory


# Check that the input data directory exists
if (!dir.exists(data_dir)) {
  stop("Input data directory not found.")
}

# Create the output directory if needed
if (!dir.exists(out)) {
  dir.create(out, recursive = TRUE)
}

#Define category labels:
# TOTAL is the total number of AI related texts in the sample (i.e., corpus size);
# NONE - texts that do not match issue categories

TOTAL <- "(all texts)"; NONE <- "(no category)"

### Analysis

## Extracting issues and correspodning regex terms

# Load the issue keyword dictionary
issue_rows <- read_csv(
  file.path(data_dir, "issues.csv"),
  col_types = cols(.default = "c"),
  na = character()
) %>%
  filter(tolower(include) == "yes", pattern != "") %>%  #filter out empty rows
  mutate(pattern = if_else(startsWith(tolower(case_sensitive), "yes"), pattern, paste0("(?i:", pattern, ")")))
issues <- issue_rows %>%  # this is my keyword dictionary
  group_by(issue) %>% # groups the rows by issue category
  summarise(pattern = paste0("(?:", pattern, ")", collapse = "|"),  # combines all regex into a single regex expression, separated by |
            terms = n(),
            .groups = "drop"
  )

# e.g., data_centers would look like: (?:electricity)\|(?:water consumption) | .... other regex patterns

issues <- issues[match(unique(issue_rows$issue), issues$issue), ] # maintain the original category order from the input sheet. Not strictly needed
cat(sprintf("%d categories, %d terms\n", nrow(issues), nrow(issue_rows))) # summarizes number of categories and terms

## Matching sampled text to issues based on regex
smp <- read_csv(file.path(data_dir, "texts_sample.csv"), # Load sample corpus
                col_types = cols(.default = "c"))

# for each row in the issues dataframe, the sample looks through the text column, and sees
# if it matches the regex for that issue
for (j in seq_len(nrow(issues))) { # Number of issue categories to look through
  smp[[issues$issue[j]]] <- grepl( #Creates new column named after issue category j, grep1 is the check, returning TRUE if a match is found
    issues$pattern[j], # retrieves regex for issue category j
    smp$text, #the text column
    perl = TRUE
  )
}

smp[[NONE]] <- !Reduce(`|`, smp[issues$issue]) # Create a field for 'no category', returning TRUE is there are zero matches across all issue categories
cat(sprintf("Sample: %s texts from %d subreddits; %.0f%% mention at least one category\n", # Summarize texts that mention at least one issue category, vs those with zero
            comma(nrow(smp)), n_distinct(smp$subreddit), 100 * mean(!smp[[NONE]])))

# Compare results to full run. The full run uses the same script logic, just applied to a larger sample.
# NOTE - LLM provided idea to do a sample comparison with the full run, rather than sharing the full data file.
# The sample "smp" has separate 'full_' columns providing the TRUE/FALSE mapping for each issue category

agree <- bind_rows(lapply(issues$issue, function(i) { #for each issue, apply function, and generates a dataframe, and combines into single dataframe
  full <- as.logical(smp[[paste0("full_", i)]]) #create a new dataframe called full for each issue from the full run
  tibble(issue = i, texts = sum(!is.na(full)), matched_here = sum(smp[[i]]), matched_full_run = sum(full, na.rm = TRUE), #Compares results for sample vs full run
         agreement = mean(smp[[i]] == full, na.rm = TRUE)) # proportion of instances where they agree
}))
write_csv(agree, file.path(out, "A3_agreement_with_full_run.csv"))
cat(sprintf("Agreement with the full run's flags: %.2f%% of text x category pairs (lowest: %s, %.1f%%)\n",
            100 * weighted.mean(agree$agreement, agree$texts, na.rm = TRUE), agree$issue[which.min(agree$agreement)],
            100 * min(agree$agreement, na.rm = TRUE)))

# This is a deterministic process so as expected, agreement is 100%.

# Shares in the sample (unweighted - the results reweight proportions based on sample draws from the full dataset)
share_sample <- smp %>% summarise(across(all_of(issues$issue), mean)) %>% #summarize mean times you see an issue across all texts
  pivot_longer(everything(), names_to = "issue", values_to = "share_of_sample_texts") %>%
  arrange(desc(share_of_sample_texts))
write_csv(share_sample, file.path(out, "A4_shares_in_sample.csv"))

# OPTIONAL - Generates hand-check sheet for method precision
# up to 10 texts per issue category. I had used hand sampling validation of precision for
# the overall keyword search, so Claude also generated it for this step
# However, I didn't have time to complete this yet

set.seed(20261118) # set a seed to sample texts for manual validation.

SNIPPET <- 600 # limit characters for each text to 600

# Reduces text to 600 characters to keep review manageable for excel
snippet <- function(text, pattern) {
  if (is.na(text) || nchar(text) <= SNIPPET) return(text)
  pos <- regexpr(pattern, text, perl = TRUE)[1]
  if (pos < 1) return(substr(text, 1, SNIPPET))
  start <- max(1, min(pos - SNIPPET %/% 2, nchar(text) - SNIPPET + 1))
  paste0(if (start > 1) "..." else "", substr(text, start, start + SNIPPET - 1), if (start + SNIPPET - 1 < nchar(text)) "..." else "")
}


check_sheet <- bind_rows(lapply(seq_len(nrow(issues)), function(j) { # generate the issue categories, and apply the function, combining into a single dataframe
  hit <- smp[smp[[issues$issue[j]]], ] # Only include texts classified as true for issue category
  if (!nrow(hit)) return(NULL) # If NULL, skip that category
  hit <- hit[sample(nrow(hit), min(10, nrow(hit))), ] # randomly sample up to 10 texts (or all available texts)
  tibble(issue = issues$issue[j], # Validation dataframe with issue, subreddit, submission/comment
         subreddit = hit$subreddit,
         kind = hit$kind, id = hit$id,
         text = vapply(hit$text, snippet, "",  #applies snippet to the text

                       pattern = issues$pattern[j],
                       USE.NAMES = FALSE),
         relevant = "",
         notes = "")
}))
write_excel_csv(check_sheet, file.path(out, "A5_hand_check_sheet.csv"))

## FIGURES

# set parameters
START <- "2021-11"; END <- "2026-10"; NOW <- c("2026-01", "2026-10")
EXCLUDE <- "mentalhealth"        # bans AI posts, so its near-zero AI share reflects moderation
TOPIC_SUBS <- c("AskReddit", "ChatGPT", "ClaudeAI", "antiai", "aiwars", "accelerate", "technology", "jobs",
                "recruitinghell", "climate", "environment", "politics", "Conservative", "democrats",
                "LateStageCapitalism", "Virginia", "wisconsin")       # the 17 subreddits of the topic models

# colors for each subreddit
GROUP_COLS <- c("AI communities" = "#882255", "Tech" = "#CC6677", "Work and creative" = "#DDAA33", "Environment" = "#44AA99",
                "Politics" = "#1F4E79", "State and local" = "#E07B39", "AskReddit" = "#444444")

# Group political subreddits
POLITICS <- c("Politics: general", "Politics: partisan", "Politics: ideological", "Cross-partisan Q&A")

#Rename issues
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
issue_label <- function(x) ifelse(x %in% names(ISSUES), ISSUES[x], gsub("_", " ", x))
to_group <- function(x) case_when(x %in% POLITICS ~ "Politics", x == "General (comparator)" ~ "AskReddit",
                                  x %in% names(GROUP_COLS) ~ x)

# set baseline plot specifications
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
x_linear <- function(top, labels = comma) {
  b <- pretty(c(0, top)); scale_x_continuous(breaks = b, limits = range(b), labels = labels, expand = c(0, 0))
}
save_fig <- function(p, name, data, w = 9, h = 5.5) {
  ggsave(file.path(out, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
  write_csv(data, file.path(out, paste0(name, ".csv")))
  cat("  ", name, "\n")
}

# We compute data from the full run
iss <- read_csv(file.path(data_dir, "issue_monthly.csv"), show_col_types = FALSE) %>%
  filter(month >= START, month <= END, !subreddit %in% EXCLUDE) %>% mutate(n = posts + comments, group = to_group(category))

# DAta notes
SOURCE <- paste0("Source: Reddit (Arctic Shift archive), ", n_distinct(iss$subreddit), " subreddits, Nov 2021-Oct 2026.")
POLITICS_NOTE <- "Politics combines general, partisan, ideological and cross-partisan Q&A subreddits."
whole <- sort(unique(iss$subreddit[iss$scope == "whole"]))
ISSUE_NOTE <- paste0("AI texts: posts and comments matching the AI keywords",
                     if (length(whole)) paste0("; all posts and comments in r/", paste(whole, collapse = ", r/")), ".",
                     " A text can mention several issues. Issues: keyword categories (hand-built regular expressions).")
cat(sprintf("Full counts: %s AI texts in %d subreddits\n", comma(sum(iss$n[iss$issue == TOTAL])), n_distinct(iss$subreddit)))

# Share of AI texts mentioning each issue, by `key` (all texts of the key pooled) - used in F7a and F7d
issue_share <- function(d, key) d %>% filter(!is.na(.data[[key]])) %>% group_by(key = .data[[key]], issue) %>%
  summarise(n = sum(n), .groups = "drop") %>% complete(key, issue, fill = list(n = 0)) %>%
  group_by(key) %>% mutate(ai_texts = n[issue == TOTAL], pct = 100 * n / ai_texts) %>% ungroup() %>%
  filter(!issue %in% c(TOTAL, NONE)) %>% mutate(label = issue_label(issue))

# Specifications for heatmap
heatmap <- function(d, title, subtitle, note = "", xpos = "top") ggplot(d, aes(key, label, fill = pct)) +
  geom_tile(colour = "white", linewidth = 0.6) +
  geom_text(aes(label = pct1(pct), colour = pct > 0.55 * max(pct)), size = 3) +
  scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "grey15"), guide = "none") +
  scale_fill_gradient(low = "#F3F6FA", high = "#1F4E79", limits = c(0, NA), labels = pct_lab, name = "% of AI\ntexts") +
  scale_x_discrete(position = xpos) +
  labs(title = title, subtitle = subtitle, x = NULL, y = NULL, caption = wrap(SOURCE, ISSUE_NOTE, note)) +
  theme_memo(10) + theme(axis.line = element_blank(), axis.ticks = element_blank())

# F7a: the 15 most mentioned issues across the topic models' 17 subreddits, each subreddit counted once
f7a <- iss %>% filter(subreddit %in% TOPIC_SUBS) %>% issue_share("subreddit")
top15 <- f7a %>% group_by(issue, label) %>% summarise(pct = mean(pct), .groups = "drop") %>%
  slice_max(pct, n = 15, with_ties = FALSE) %>% mutate(label = reorder(label, pct))
p <- ggplot(top15, aes(pct, label)) + geom_col(width = 0.7, fill = "#1F4E79") +
  geom_text(aes(label = paste0(pct1(pct), "%")), hjust = -0.15, size = 3.2, colour = "grey25") +
  x_linear(1.1 * max(top15$pct), pct_lab) +
  labs(title = "Top 15 issues in AI discussions across subreddits, Nov 2021-Oct 2026",
       subtitle = "% of AI texts mentioning each issue: average of the 17 topic-model subreddits, each counted once",
       x = NULL, y = NULL, caption = wrap(SOURCE, ISSUE_NOTE, width = 120)) + theme_memo()
save_fig(p, "F7a_issues_top15", top15 %>% arrange(desc(pct)), w = 9, h = 6)
f7a <- f7a %>% filter(issue %in% top15$issue) %>%
  mutate(label = factor(label, levels(top15$label)), key = factor(paste0("r/", key), paste0("r/", TOPIC_SUBS)))
save_fig(heatmap(f7a, "Top 15 issues in AI discussions, by subreddit, Nov 2021-Oct 2026",
                 "% of each subreddit's AI texts mentioning each issue; the 17 topic-model subreddits", xpos = "bottom") +
           theme(axis.text.x = element_text(angle = 40, hjust = 1, vjust = 1)),
         "F7a_issues_top15_by_subreddit", f7a %>% select(subreddit = key, issue, label, n, ai_texts, pct), w = 13, h = 7)

# F7b, F7c: issues by community type and period (share of issue mentions; 10 issues in colour)
PERIODS <- c("Before ChatGPT\n(Nov 2021-\nNov 2022)", "Dec 2022-\n2024", "2025", "2026\n(Jan-Oct)")
POL_ALL <- "Politics (all political subreddits)"
F7B <- c("Politics: general", "Politics: partisan", "Cross-partisan Q&A", "State and local", "Work and creative", "Environment")
F7C <- c(POL_ALL, "Work and creative", "Environment", "State and local")
f7 <- bind_rows(iss %>% filter(category %in% F7B), iss %>% filter(category %in% POLITICS) %>% mutate(category = POL_ALL)) %>%
  mutate(period = cut(match(substr(month, 1, 4), 2021:2026) + (month == "2022-12"), c(0, 2, 4, 5, 6), PERIODS)) %>%
  group_by(category, period, issue) %>% summarise(n = sum(n), .groups = "drop")
base <- f7 %>% filter(issue %in% c(TOTAL, NONE)) %>% pivot_wider(names_from = issue, values_from = n, values_fill = 0)
if (!NONE %in% names(base)) base[[NONE]] <- 0                  # every text mentions an issue
base <- base %>% rename(ai_texts = all_of(TOTAL), no_issue = all_of(NONE))
f7 <- f7 %>% filter(!issue %in% c(TOTAL, NONE)) %>% left_join(base, by = c("category", "period"))
now <- f7 %>% filter(period == PERIODS[4])                      # 10 coloured issues: each group's top issue in 2026,
tops <- now %>% group_by(category) %>% slice_max(n, n = 1, with_ties = FALSE) %>% ungroup() %>% select(category, top = issue)
ranked <- now %>% filter(category %in% F7B) %>% group_by(issue) %>% summarise(s = sum(n / ai_texts)) %>% arrange(desc(s))
keep <- head(unique(c(tops$top, ranked$issue)), 10)            # then the highest on average
PALETTE <- c("#5B7FA6", "#D8B26E", "#6FA58C", "#C397B0", "#9DBFD8", "#C98B6B", "#A89A7C", "#8F7391", "#B9C47A", "#E39A8C")
issue_cols <- c(setNames(PALETTE[seq_along(keep)], issue_label(keep)), "Other issues" = "grey86")
light <- names(issue_cols)[colSums(col2rgb(issue_cols) * c(0.299, 0.587, 0.114)) > 165]       # dark text on these
f7 <- f7 %>% mutate(issue = ifelse(issue %in% keep, issue, "Other issues")) %>%
  group_by(category, period, issue, ai_texts, no_issue) %>% summarise(n = sum(n), .groups = "drop") %>%
  left_join(tops, by = "category") %>%
  arrange(category, period, issue != top, issue == "Other issues", match(issue, keep)) %>%      # top issue at the bottom
  group_by(category, period) %>% mutate(share = 100 * n / sum(n), ymax = cumsum(share), ymin = ymax - share) %>% ungroup() %>%
  mutate(is_top = issue == top, x = as.integer(period),
         issue = factor(ifelse(issue == "Other issues", issue, issue_label(issue)), names(issue_cols)))
issue_bars <- function(cats, name, nrow, w, h, legend = "right") {
  d <- f7 %>% filter(category %in% cats) %>% mutate(category = factor(category, cats))
  notes <- d %>% distinct(category, x, ai_texts, no_issue) %>%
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
  save_fig(p, name, d %>% transmute(category, period = gsub("\n", " ", period), issue, mentions = n, share, ai_texts, no_issue), w = w, h = h)
}
issue_bars(F7B, "F7b_issues_by_type", nrow = 2, w = 14, h = 10)
issue_bars(F7C, "F7c_issues_four_groups", nrow = 1, w = 17, h = 7.5, legend = "bottom")

# F7d: every issue by community type, 2026
iss26 <- iss %>% filter(month >= NOW[1], month <= NOW[2])
f7d <- issue_share(iss26, "group") %>%
  mutate(label = reorder(label, n, sum), group = factor(key, names(GROUP_COLS))) %>% arrange(group) %>%
  mutate(key = paste0(group, "\n(n = ", short_lab(ai_texts), ")"), key = factor(key, unique(key)))
save_fig(heatmap(f7d, "Issues mentioned in AI discussions, by community type, Jan-Oct 2026", "% of AI texts mentioning each issue", POLITICS_NOTE),
         "F7d_issues_heatmap_by_type", f7d %>% select(group, issue, label, n, ai_texts, pct), w = 10.5, h = 8.5)

# F8a: at least one issue vs none, 2026
f8a <- iss26 %>% filter(issue %in% c(TOTAL, NONE), !is.na(group), group != "Tech") %>% group_by(group, issue) %>%
  summarise(n = sum(n), .groups = "drop") %>% pivot_wider(names_from = issue, values_from = n, values_fill = 0) %>%
  mutate(!!NONE := if (NONE %in% names(pick(everything()))) .data[[NONE]] else 0) %>%
  transmute(group = factor(group, rev(names(GROUP_COLS))), ai_texts = .data[[TOTAL]], none = .data[[NONE]], issue = ai_texts - none) %>%
  pivot_longer(c(issue, none), names_to = "part", values_to = "n") %>% mutate(pct = 100 * n / ai_texts, part = factor(part, c("none", "issue")))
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

cat("Done ->", out, "\n")
