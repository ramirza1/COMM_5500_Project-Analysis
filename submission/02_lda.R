# 02_lda.R (Analysis #2 of 3)
# This script uses latent dirichlet allocation (LDA) to generate topics naturally from the underlying text

# Open the R project and run this script.

# Packages: install.packages(c("dplyr", "tidyr", "readr", "ggplot2", "scales", "jsonlite", "quanteda", "topicmodels"));
#           "wordcloud" (optional) for the word clouds

# Input data: docs_sample.csv (sample corpus with corresponding BERTtopic classifications)
# Full model results - setting and summary statistics (`run_info.json`), summaries from the full LDA model (`topics.csv`),
# top 25 terms per topic (`topic_terms_top25.csv`), topic shares by subreddit and period (`shares.csv`),
# and comparison of LDA and BERTopic (`compare_bertopic.csv`)

# Output data: topic summaries, word clouds, shared terms across topics, topic similarity heatmaps
# intertopic distance maps, topic shares by subreddit and period, # comparison of LDA and BERTtopic classifications


# Load libraries
library(dplyr)
library(tidyr)
library(readr)
library(ggplot2)
library(scales)
library(jsonlite)
library(quanteda)
library(topicmodels)

data_dir <- "data/lda" # set input data directory
out_a <- "outputs/lda/sample_model" # outputs for sample model run here
out_b <- "outputs/lda/full_model" # exhibit outputs for the full model

# Check that input directory exists
if (!dir.exists(data_dir)) {
  stop("Input data directory not found.")
}

# Create the output directories if needed
if (!dir.exists(out_a)) {
  dir.create(out_a, recursive = TRUE)
}

if (!dir.exists(out_b)) {
  dir.create(out_b, recursive = TRUE)
}


full_info <- fromJSON(file.path(data_dir, "full", "run_info.json")) # Extract the key info from the full LDA run (e.g., number of documents
# vocabulary (unique terms), agreement with BERTtopic)

# Model assumptions
my_k_val <- 15                   # consistent with BERTopic
my_method <- "Gibbs" # Using Gibbs sampling for estimation
my_alpha_constant <- 5 # Total concentration of document-topic Dirichlet prior
my_alpha <- my_alpha_constant / my_k_val # Prior concentration per topic
my_seed <- 100 # set seed
gibbs_burnin <- 1000 # Discard 1,000 iteratoins before retaining smaples
gibbs_iter <- 2000 # Number of sampling iterations following burn-in
gibbs_thin <- 100 # retain a sample every 100 iterations

# Agreement between two partitions of the same documents
ari <- function(a, b) {                                    # adjusted Rand index
  tab <- table(a, b); n <- sum(tab); c2 <- function(x) sum(choose(x, 2))
  idx <- c2(tab); ea <- c2(rowSums(tab)); eb <- c2(colSums(tab)); exp_ <- ea * eb / choose(n, 2)
  (idx - exp_) / ((ea + eb) / 2 - exp_)
}
nmi <- function(a, b) {                                    # normalised mutual information (geometric mean)
  p <- table(a, b) / length(a); pa <- rowSums(p); pb <- colSums(p); nz <- p > 0
  mi <- sum(p[nz] * log(p[nz] / outer(pa, pb)[nz]))
  h <- function(x) -sum(x[x > 0] * log(x[x > 0]))
  mi / sqrt(h(pa) * h(pb))
}



## Fit LDA model on the sample

# load sample  - 3,505 documents for 17 subreddits
docs <- read_csv(file.path(data_dir, "docs_sample.csv"), # read sample - this has pre-generated extracted text terms in "tokens column"
                 col_types = cols(.default = "c",
                                  bertopic = "i")) # topic assignment in BERTtopic model for each document (e.g., "jobs, automation, workers")
cat(sprintf("A. %s documents from %d subreddits\n", comma(nrow(docs)), n_distinct(docs$subreddit)))

# The tokens are already cleaned, lemmatized and stopword-free (02_topics.py), so they are only split on spaces
# Pre-cleaning steps from topics.py (BERTtopic script)
# 1. Remove bot content, automated boilerplate, and duplicate texts
# 2. Remove quoted lines, URLS (but retain visible text of Markdown hyperlinks), username mentions, markdown formatting
# 3. Normalize whitespace and decode HTML
# 4. Exclude texts below 20 words (both before and after cleaning)
# 5. Remove exact duplicates of clean text
# 6. Randomly sample within subreddit x periods for 17 subreddits and five time periods (pre ChatGPT, 2023, 2024, 2025, 2026)
# 7 Convert text to lowercase
# 8. lemmatize words using the "simplemma" function
# 9. Remove stopwords - sourced from standard English stopword dictionaries ("scikit-learn", "snowball"),
# general AI terms (e.g., AI, LLM), Reddit-specific terminology (e.g., subreddit, upvote, comment), conversational filler,
# selected place names (only for local subreddits)
# 10. Retain tokens of at least three characters starting with a letter.
# 11. Extract unigrams and store as space-separated words in "tokens".

data.corpus <- corpus(docs,  # Define corpus based on unique ids and extracted text tokens
                      docid_field = "id",
                      text_field = "tokens"
)
data_dfm <- dfm(tokens(data.corpus,  # create document-feature-matrix
                       what = "fastestword"),  # fastest word split the text on white space - space-delimited words from tokens split into individual tokens
                tolower = FALSE
)
min_docfreq <- max(2, # Min doc frequency - terms should appear in at least 5 documents (lower thresholds for fewer overall documents)
                   min(5,
                       nrow(docs) %/% 200))
vocab_before <- nfeat(data_dfm) # Number of unique terms before applying the minimum document frequency
data_dfm <- dfm_trim(data_dfm, min_docfreq = min_docfreq, docfreq_type = "count") # apply the minimum document frequency
empty <- ntoken(data_dfm) == 0 #count documents with zero tokens after applying min frequency
data_dfm <- data_dfm[!empty, ] # remove empty documents
cat(sprintf("   vocabulary %s words (%s before dropping words in fewer than %d documents); %d empty documents dropped\n",
            comma(nfeat(data_dfm)), comma(vocab_before), min_docfreq, sum(empty)))

cat(sprintf("Empty documents after vocabulary trimming: %s of %s (%.2f%%)\n",
            comma(sum(empty)), comma(length(empty)), 100 * mean(empty)))

# 3,328 terms (down from 13,554 before dropping words in fewer than five docs)
# However, only one document removed

# 2. Run the LDA
cat(sprintf("   LDA: k = %d, %s, alpha = %.3g, %d burn-in + %d iterations, seed %d ...\n", # display assumptions
            my_k_val, my_method, my_alpha, gibbs_burnin, gibbs_iter, my_seed))
t0 <- Sys.time() # get system time
tm <- LDA(convert(data_dfm, to = "topicmodels"), k = my_k_val, method = my_method, # Run the LDA, with specifications
          # convert turns the quanteda DFM into one compatible with topic-models package
          control = list(alpha = my_alpha, seed = my_seed, burnin = gibbs_burnin, iter = gibbs_iter, thin = gibbs_thin))
cat(sprintf("   fitted in %.1f min\n", as.numeric(difftime(Sys.time(), t0, units = "mins")))) # report time of run
print(get_terms(tm, 25)) #display top 25 terms per topic

# 3. Topics, shares, examples, agreement with BERTopic
beta <- exp(tm@beta); colnames(beta) <- tm@terms              # topic x word probabilities
# Extract topic-word probabilities from the model (i.e., the likelihood each term appearing in each topic)
dim(beta) # (15 topics, 3,328 terms)

gamma <- tm@gamma                                             # document x topic probabilities
# Extract topic-document probabilities (i.e., the estimated proportion of each text/document assigned to that topic.)
# LDA extimates a mixture of topics within each document, so probabilities add up to 1.
dim(gamma) # (3504 texts, 15 topics)

d <- docs[match(tm@documents, docs$id), ] # retrieve documents in fitted LDA and align order with document-topic probability matrix
d$topic <- max.col(gamma, ties.method = "first") #Assigns each document to its most probable LDA topic
d$topic_prob <- gamma[cbind(seq_len(nrow(gamma)), d$topic)]  # retrieves probability associated with most probable topic
# Extract and rank top 25 most probably words for each topic
terms_a <- bind_rows(lapply(seq_len(my_k_val), function(k) {
  w <- sort(beta[k, ], decreasing = TRUE)[1:25]
  # Data frame with topic, top 25 terms, rank, and probability
  tibble(topic = k,
         rank = 1:25,
         term = names(w),
         probability = round(unname(w), 5))
}))

# Dataframe with topics, # of documents per topic, proportion of documents assigned to the topic, mean estimated topic proportion across all docs, top 10 terms

topics_a <- tibble(topic = seq_len(my_k_val),
                   documents = tabulate(d$topic, nbins = my_k_val),
                   share_documents = round(documents / nrow(d), 4),
                   share_probability = round(colMeans(gamma), 4),
                   top_terms = vapply(seq_len(my_k_val), function(k)
                     paste(terms_a$term[terms_a$topic == k][1:10],
                           collapse = ", "), ""))

# Count documents assigned to each topic by subreddit and period
cells_a <- d %>% count(subreddit, period, topic, name = "documents")

#Identify documents with BERTtopic assignments
ok <- !is.na(d$bertopic)

# Calculate agreement between LDA and BERTtopic
agree_a <- if (any(ok)) list(documents_compared = sum(ok), ari = round(ari(d$topic[ok], d$bertopic[ok]), 3),
                             nmi = round(nmi(d$topic[ok], d$bertopic[ok]), 3)) else list()

# Calculate  distribution of BERTopic assignments within each LDA topic
compare_a <- if (any(ok)) d[ok, ] %>% count(lda = topic, bertopic, name = "documents") %>%
  group_by(lda) %>% mutate(share_of_lda_topic = documents / sum(documents)) %>% ungroup() else NULL


write_excel_csv(topics_a, file.path(out_a, "topics.csv"))
write_csv(terms_a, file.path(out_a, "topic_terms_top25.csv"))
write_csv(cells_a, file.path(out_a, "shares_counts.csv"))
write_json(list(documents = nrow(d), empty_documents_dropped = sum(empty), vocabulary = nfeat(data_dfm),
                settings = list(k = my_k_val, alpha = my_alpha, seed = my_seed, burnin = gibbs_burnin, iter = gibbs_iter,
                                thin = gibbs_thin, min_docfreq = min_docfreq),
                log_likelihood = as.numeric(logLik(tm)), agreement_with_bertopic = agree_a),
           file.path(out_a, "run_info.json"), auto_unbox = TRUE, pretty = TRUE)
if (length(agree_a)) cat(sprintf("   agreement with BERTopic on these %s documents: ARI %.2f, NMI %.2f\n",
                                 comma(agree_a$documents_compared), agree_a$ari, agree_a$nmi))
top3 <- function(terms, k) vapply(seq_len(k), function(t) paste(head(terms$term[terms$topic == t], 3), collapse = ", "), "")


## Visualize sample LDA results
#

# General chart specifications
lda_charts <- function(dir, name, terms, beta, doc_share, cell_counts, compare, agreement, tlab) {
  k <- length(doc_share)
  save <- function(p, file, w, h) ggsave(file.path(dir, file), p, width = w, height = h, dpi = 200, bg = "white")
  if (requireNamespace("wordcloud", quietly = TRUE)) {
    cols <- if (k > 9) 4 else 3; rows <- ceiling(k / cols)
    png(file.path(dir, "wordclouds.png"), width = cols * 3.1, height = rows * 3.1 + 0.45, units = "in", res = 200) # Wordcloud specifications
    par(mfrow = c(rows, cols), mar = c(0, 0, 1.1, 0), oma = c(0, 0, 2, 0))
    for (t in seq_len(rows * cols)) {
      if (t <= k) {
        d <- terms[terms$topic == t, ]
        set.seed(0)
        suppressWarnings(wordcloud::wordcloud(d$term, d$probability, scale = c(3.2, 0.6), min.freq = 0, max.words = 25,
                                              random.order = FALSE, rot.per = 0.1, colors = viridisLite::viridis(8, end = 0.9)))
        title(paste("Topic", t), cex.main = 1.1, font.main = 2, line = 0.2)
      } else plot.new()
    }
    mtext(paste0(name, ": top 25 words per topic (size = probability)"), outer = TRUE, cex = 1.2, line = 0.5)
    dev.off()
  } else cat("  (word clouds skipped: install.packages(\"wordcloud\"))\n")

  # shared_terms.png, words in the top 25 of three or more topics


  shared <- terms %>% group_by(term) %>% summarise(topics = list(sort(topic)), n_topics = n(), .groups = "drop") %>%
    filter(n_topics >= 3) %>% arrange(desc(n_topics), term)
  write_csv(shared %>% mutate(topics = vapply(topics, paste, "", collapse = ", ")), file.path(dir, "shared_terms.csv"))
  if (nrow(shared)) {
    sh <- head(shared, 40) %>% unnest(topics) %>% mutate(term = factor(term, levels = rev(head(shared$term, 40))))
    p <- ggplot(sh, aes(topics, term)) + geom_point(colour = "#2b6cb0", size = 2) +
      scale_x_continuous(breaks = seq_len(k), limits = c(0.5, k + 0.5)) +
      labs(x = "topic", y = NULL, title = paste0(name, ": words in the top 25 of three or more topics")) +
      theme_minimal(10) + theme(panel.grid.minor = element_blank())
    save(p, "shared_terms.png", 0.45 * k + 3, 0.28 * nlevels(sh$term) + 1.5)
  }


  # topic_similarity.png  cosine similarity of the topics' word distributions (high = candidates to merge)

  B <- beta; basis <- "all words"
  if (is.null(B)) {                                         # saved model: its top 25 words per topic
    B <- terms %>% select(topic, term, probability) %>%
      pivot_wider(names_from = term, values_from = probability, values_fill = 0, values_fn = sum) %>%
      arrange(topic) %>% select(-topic) %>% as.matrix()
    basis <- "their top 25 words"
  }
  Bn <- B / sqrt(rowSums(B^2)); sim <- Bn %*% t(Bn); diag(sim) <- NA
  sd <- expand.grid(i = seq_len(k), j = seq_len(k)) %>% mutate(v = sim[cbind(i, j)])
  cut <- quantile(sd$v, 0.85, na.rm = TRUE)
  p <- ggplot(sd, aes(j, i, fill = v)) + geom_tile() +
    geom_text(aes(label = ifelse(is.na(v), "", sprintf("%.2f", v)), colour = !is.na(v) & v > cut), size = 1.9) +
    scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "black"), guide = "none") +
    scale_fill_gradient(low = "#f7fbff", high = "#08306b", na.value = "grey85", name = "cosine\nsimilarity") +
    scale_y_reverse(breaks = seq_len(k), labels = tlab, expand = c(0, 0)) + scale_x_continuous(breaks = seq_len(k), expand = c(0, 0)) +
    labs(x = NULL, y = NULL, title = paste0(name, ": how similar the topics are (high = candidates to merge)"),
         subtitle = paste("Cosine similarity of the topics' word distributions, over", basis)) +
    theme_minimal(9) + theme(panel.grid = element_blank(), axis.text.y = element_text(size = 7))
  save(p, "topic_similarity.png", 0.5 * k + 5, 0.4 * k + 2)


  # topic_map.png         intertopic distance map (as in LDAvis): Jensen-Shannon distance, scaled to two dimensions

  P <- B / rowSums(B)
  js <- function(p, q) { m <- (p + q) / 2; kl <- function(a, b) sum(ifelse(a > 0, a * log(a / b), 0)); sqrt((kl(p, m) + kl(q, m)) / 2) }
  D <- matrix(0, k, k)
  for (i in seq_len(k)) for (j in seq_len(k)) if (i < j) D[i, j] <- D[j, i] <- js(P[i, ], P[j, ])
  xy <- cmdscale(D, k = 2)
  md <- tibble(x = xy[, 1], y = xy[, 2], topic = seq_len(k), share = doc_share, lab = tlab)
  p <- ggplot(md, aes(x, y)) +
    geom_point(aes(size = share), shape = 21, fill = "#9ecae1", colour = "#2b6cb0", alpha = 0.7) +
    geom_text(aes(label = topic), size = 3.2, fontface = "bold") +
    geom_text(aes(label = sub("^\\d+: ", "", lab)), size = 2.4, vjust = 2.6, colour = "grey30") +
    scale_size_area(max_size = 20, labels = percent, name = "share of\ndocuments") +
    scale_x_continuous(expand = expansion(mult = 0.15)) + scale_y_continuous(expand = expansion(mult = 0.15)) +
    labs(x = "dimension 1", y = "dimension 2", title = paste0(name, ": intertopic distance map"),
         subtitle = paste0("Topics placed by how different their word distributions are (Jensen-Shannon distance over ",
                           basis, "): close = similar.\nCircle size: share of documents (each counted under its most likely topic).")) +
    theme_minimal(10) + theme(plot.title = element_text(face = "bold"), panel.grid = element_blank(),
                              axis.text = element_blank(), panel.border = element_rect(fill = NA, colour = "grey80"))
  save(p, "topic_map.png", 10, 8)


  # shares_subreddit.png, shares_period.png, share of documents by most likely topic

  share_plot <- function(col, file) {
    s <- cell_counts %>% group_by(.data[[col]], topic) %>% summarise(n = sum(documents), .groups = "drop") %>%
      group_by(.data[[col]]) %>% mutate(share = n / sum(n)) %>% ungroup() %>%
      complete(.data[[col]], topic = seq_len(k), fill = list(n = 0, share = 0))
    if (col == "period") s$period <- factor(s$period, intersect(PERIOD_ORDER, unique(s$period)))
    p <- ggplot(s, aes(.data[[col]], topic, fill = share)) + geom_tile() +
      geom_text(aes(label = ifelse(share >= 0.01, sprintf("%.0f%%", 100 * share), ""), colour = share > 0.15), size = 2) +
      scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "black"), guide = "none") +
      scale_fill_gradient(low = "#f7fbff", high = "#08306b", labels = percent, name = "share of the\ncolumn's texts") +
      scale_y_reverse(breaks = seq_len(k), labels = tlab, expand = c(0, 0)) + scale_x_discrete(expand = c(0, 0)) +
      labs(x = NULL, y = NULL, title = paste0(name, ": topic shares by ", col), subtitle = "Each text counted under its most likely topic") +
      theme_minimal(9) + theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 30, hjust = 1),
                               axis.text.y = element_text(size = 7))
    save(p, file, 1.1 * length(unique(s[[col]])) + 5, 0.32 * k + 1.8)
  }
  share_plot("subreddit", "shares_subreddit.png")
  share_plot("period", "shares_period.png")

  # compare_bertopic.png  where each LDA topic's documents fall in BERTopic's topics


  if (!is.null(compare) && nrow(compare)) {
    p <- ggplot(compare, aes(factor(bertopic), lda, fill = share_of_lda_topic)) + geom_tile() +
      geom_text(aes(label = ifelse(share_of_lda_topic >= 0.05, sprintf("%.0f%%", 100 * share_of_lda_topic), ""),
                    colour = share_of_lda_topic > 0.4), size = 2) +
      scale_colour_manual(values = c(`TRUE` = "white", `FALSE` = "black"), guide = "none") +
      scale_fill_gradient(low = "#f7fbff", high = "#08306b", labels = percent, name = "share of the\nLDA topic") +
      scale_y_reverse(breaks = seq_len(k), labels = tlab, expand = c(0, 0)) +
      labs(x = "BERTopic topic", y = NULL, title = paste0(name, ": where each LDA topic's documents fall in BERTopic"),
           subtitle = if (!is.null(agreement$ari)) sprintf("Same %s documents. ARI %.2f, NMI %.2f (0 = no agreement, 1 = identical)",
                                                           comma(agreement$documents_compared), agreement$ari, agreement$nmi)) +
      theme_minimal(9) + theme(panel.grid = element_blank(), axis.text.y = element_text(size = 7))
    save(p, "compare_bertopic.png", 0.35 * length(unique(compare$bertopic)) + 5, 0.32 * k + 1.8)
  }
  cat("  charts ->", dir, "\n")
}

# Order the time periods on axis
PERIOD_ORDER <- c("before ChatGPT", "Dec 2022-2023", "Dec 2022-2024", "2024", "2025", "2026 (Jan-Oct)")


# Function to generate the above charts
lda_charts(out_a, sprintf("LDA on the sample (%s documents, k = %d)", comma(nrow(d)), my_k_val), terms_a, beta,
           topics_a$share_documents, cells_a, compare_a, agree_a, paste0(seq_len(my_k_val), ": ", top3(terms_a, my_k_val)))

## Reproduce full model results

# Generate correspond objects to sample "a" objects
# Import saved full model results
topics_b <- read_csv(file.path(data_dir, "full", "topics.csv"), show_col_types = FALSE)
terms_b <- read_csv(file.path(data_dir, "full", "topic_terms_top25.csv"), show_col_types = FALSE)
shares_b <- read_csv(file.path(data_dir, "full", "shares.csv"), show_col_types = FALSE)
compare_b <- read_csv(file.path(data_dir, "full", "compare_bertopic.csv"), show_col_types = FALSE)

# Determine number of topics
k_b <- nrow(topics_b)

# Generate topic labels using the three most probable terms
tlab_b <- paste0(seq_len(k_b), ": ", top3(terms_b, k_b))

# Display full model summary statistics
cat(sprintf("B. The paper's model: %s documents, k = %d, vocabulary %s; agreement with BERTopic ARI %s, NMI %s\n",
            comma(full_info$documents),
            k_b,
            comma(full_info$vocabulary),
            full_info$agreement_with_bertopic$ari,
            full_info$agreement_with_bertopic$nmi))

# Generate visualizations for the full model
lda_charts(
  out_b,
  sprintf("LDA, %s documents (k = %d)",
          comma(full_info$documents), k_b),
  terms_b,
  NULL,
  topics_b$share_documents,
  shares_b %>% select(subreddit, period, topic, documents),
  compare_b,
  full_info$agreement_with_bertopic,
  tlab_b
)

# Export topic summaries
write_csv(topics_b, file.path(out_b, "topics.csv"))

cat("Done -> outputs/lda\n")



