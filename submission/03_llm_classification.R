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
# You are coding Reddit posts and comments about artificial intelligence for a
# research study. Code the provided text below on the dimensions that follow.
#
# GENERAL RULES
# - Code only the text provided. Do not guess at the thread, the author or
#   anything not in the text, and do not invent missing conversational context.
# - Use the subreddit name as context. It can help establish AI relevance (see
#   1), disambiguate terms and implicit references, and choose between plausible
#   topics. Do not infer the writer's attitudes or position, the valence, the
#   emotion or the arousal from the perceived orientation of the subreddit:
#   these must rest on the text.
# - For a post, code the title and the body together as one text. Comments have
#   no title.
# - Code what the text expresses as a typical reader would perceive it. You
#   cannot know how the writer actually felt. Code the emotion the text
#   expresses, not the reaction it might provoke in a reader.
# - If the text is sarcastic or ironic, code what the writer means, not the
#   literal words.
# - Interpret terms in context. A word that matches an AI term may mean
#   something else (e.g., "AGI" for adjusted gross income, "Claude" or
#   "Gemini" as a person or star sign).
# - Each label below is followed by a code in square brackets. In your output,
#   use the codes exactly as written. Do not paraphrase, abbreviate or invent
#   codes except where a field asks for a new name.
# - If the text quotes or shares someone else's words (an article, a statement,
#   a post) without comment, assume the poster shares the views and emotions
#   expressed. If the poster comments on the quote, code the poster's view.
# - The target is who or what the emotion and evaluation are aimed at, which
#   may differ from what the text is about.
#
# 1. AI RELEVANCE
# Is the text relevant to artificial intelligence (AI tools, models, products,
# companies, capabilities, or AI's effects on people and society)? Return true
# or false. If false, return null for every other field.
# - AI need not be the main subject. A meaningful reference to AI counts even
#   when AI is incidental: a passing mention within a broader discussion, a
#   comparison between AI and other technologies, or a distinction between AI
#   and conventional automation or software.
# - In subreddits about AI (AI tools, AI art, debates about AI), a text that
#   takes part in a recognisable AI debate theme (e.g., artists' livelihoods,
#   creativity, jobs and automation) is relevant even if it does not name AI.
#   The subreddit name alone is not enough: the text itself must engage with
#   such a theme. In other subreddits, the text must itself refer to AI.
# - Exclude accidental keyword matches, terms with meanings unrelated to AI, and
#   texts whose AI relevance cannot reasonably be established.
# - Films, books, TV programmes, games and other cultural works about AI count
#   only when the text engages with AI as a concept, technology, theme or
#   social phenomenon. Merely naming or rating a cultural work about AI does not
#   make a text relevant.
#
# 2. TOPICS
# Assign every topic that is central to the text. If one topic is central and
# another is only mentioned in passing, assign only the central one. If two or
# more topics are equally central, assign all of them. Topics describe what the
# text is about, not how the writer feels about it. If AI is incidental to the
# text, the topic is what the text is about (e.g., applicant screening software
# in a job search is Job hunt).
#
# Some topics are about doing things with AI (functional): Job hunt, Working
# with AI, Coding and AI development. Use these only when the text is about the
# practical activity itself. Commentary on what AI does to jobs, hiring, work or
# people goes under the commentary topics (e.g., Labor and automation, AI
# capabilities).
#
# Work and the economy
# - Job hunt [job_hunt]: functional job seeking: looking for work; applications,
#   resumes, interviews, hiring; using AI to apply, or being screened by AI.
#   Commentary on how AI is changing hiring or the job market goes under Labor
#   and automation.
# - Labor and automation [labor_automation]: AI replacing or changing jobs;
#   layoffs, job loss, wages, workers, the future of work; commentary on how AI
#   changes hiring, careers and the job market.
# - Economy and capitalism [economy_capitalism]: AI and the wider economy;
#   taxes, income, inequality, capitalism, competition between countries
#   (e.g., US and China).
# - Education [education]: use of AI in schools or universities; use of AI by
#   teachers or students; AI for homework; accusations of cheating using AI;
#   how AI affects education.
#
# Using AI
# - Working with AI [working_with_ai]: functional use or planned use of AI
#   tools, including chatbots, for personal, professional, academic and everyday
#   tasks: prompting, writing, research, summarising, data analysis,
#   productivity, business workflows, and using AI agents for a task; what
#   people use AI for, how, and how well it works for them. Excludes software
#   development and building AI systems (Coding and AI development), emotional
#   relationships with AI (Companion chatbots), and uses where a more specific
#   topic applies (e.g., Health and medicine, Education). General claims about
#   what AI can or cannot do go under AI capabilities.
# - Coding and AI development [coding_with_ai]: AI-assisted programming and
#   software development, including coding assistants, code generation,
#   debugging, IDE integration, installing and configuring coding tools, and
#   comparisons between AI coding tools and workflows; building and configuring
#   AI agents, agentic workflows, tool integrations and custom AI-powered
#   applications, including low-code and no-code approaches. Using an AI agent
#   for a task is Working with AI; building or configuring one is Coding and AI
#   development.
# - Companion chatbots [companion_chatbots]: romantic, friendship or emotional
#   relationships with AI; children and AI companions; dependence on chatbots.
#
# AI content and creativity
# - AI slop and fakes [ai_images_slop]: AI-generated content seen as
#   low-quality, unwanted or deceptive, in any medium (images, video, audio,
#   text): slop, deepfakes, fake photos, AI porn. This topic is about the
#   content itself (its quality, whether it is fake). How AI content spreads
#   online and what it does to platforms and trust goes under AI and social
#   media; political deepfakes go under National politics.
# - AI art [ai_art]: AI and artists; whether AI output is art; creativity,
#   craftsmanship and artistic legitimacy; training models on artists' work
#   when framed as fairness to artists or their consent. When the text frames
#   training or copying legally (infringement, licensing, lawsuits), use Law and
#   regulation; assign both only when both are central.
# - Creative media [creative_media]: AI in creative and entertainment media
#   and their production and consumption: film, television, music, literature,
#   audiobooks, animation, video games, voice acting. Artistic legitimacy goes
#   under AI art; low-quality or deceptive content under AI slop and fakes.
#   Assign more than one where each is substantively discussed.
# - AI and social media [ai_social_media]: AI's role in social media and the
#   wider online information environment: bots and automated accounts,
#   AI-generated posts and comments, artificial engagement, manipulation of
#   online discussion, misinformation and disinformation, fact-checking,
#   information quality, authenticity and trust online. Includes beneficial as
#   well as harmful uses (e.g., AI for fact-checking).
#
# The AI industry and technology
# - AI companies and models [ai_companies_models]: OpenAI, Anthropic, DeepSeek
#   and others; model releases; open source; business and valuations.
# - AI capabilities [ai_capabilities]: what current AI can and cannot do, how
#   well it works and how useful it is; evaluations of its strengths, limits and
#   impact; how models are trained.
# - AGI and superintelligence [agi]: progress toward artificial general
#   intelligence or superintelligence; timelines; the singularity. Risks to
#   humanity and control over AI go under Humans vs machines.
# - Humans vs machines [humans_vs_machines]: AI and humanity's future; control
#   over AI; robots; existential risk.
# - AI consciousness [ai_consciousness]: whether AI can think, feel or be
#   conscious.
#
# Politics, law and society
# - National politics [national_politics]: politicians, parties, elections; AI
#   in campaigns and political deepfakes.
# - Law and regulation [law_regulation]: legal and regulatory issues relating
#   to AI: copyright, intellectual property, licensing, fair use, contracts,
#   liability, lawsuits and courts, legal personhood, existing laws and proposed
#   regulation. Copyright infringement, licensing and legal ownership go here;
#   artistic expression, creativity and the legitimacy of AI art go under AI
#   art. Assign both only when both are central.
# - Data centers [data_centers]: data centers and their energy, water and
#   environmental impact; local opposition.
# - Privacy and surveillance [privacy_surveillance]: use of AI to enhance
#   surveillance, tracking or facial recognition; collection and use of
#   personal data by AI systems and companies.
# - Health and medicine [health_medicine]: AI for self-diagnosis or medical
#   advice; AI in diagnostics and healthcare; medical and scientific
#   discoveries enabled by AI.
# - Military and national security [military_security]: AI in the military and
#   warfare, including AI drones and autonomous weapons; AI and national
#   security; cybersecurity.
# - Disability and accessibility [disability_accessibility]: AI as an
#   accessibility tool; disabled people's use of AI; ableism arguments in AI
#   debates.
# - Pro/anti AI debate [pro_anti_debate]: arguments between pro-AI and anti-AI
#   people; the debate itself.
# - "Clanker" and anti-AI slurs [clanker_slurs]: discussion of insults for AI
#   or AI users and whether they are offensive.
#
# If the text is about AI but no topic above fits, leave "labels" empty and
# describe the topic in 2 to 5 words in "proposed_new_topic". Otherwise set
# "proposed_new_topic" to null.
#
# 3. TARGETS
# List each entity the writer evaluates or directs emotion toward, using these
# labels:
# - AI as a technology (AI in general) [ai_technology]: includes evaluations of
#   AI's effects on jobs, people and society, and a named product used as
#   shorthand for AI in general (e.g., "decisions made by ChatGPT" meaning
#   decisions made by AI). Use companies, businesses or government only when the
#   text refers to them directly.
# - Specific AI products or models (e.g., ChatGPT, Claude, Midjourney, Sora)
#   [ai_products]: when the evaluation concerns a specific product or model:
#   its features, performance or characteristics. Naming a product does not by
#   itself make it the target.
# - AI companies or their leaders (e.g., OpenAI, Anthropic, Nvidia, Sam Altman,
#   Dario Amodei) [ai_companies]: companies that develop or supply AI, and
#   their leaders.
# - Businesses and employers (not AI companies) [businesses_non_ai]:
#   businesses, employers and commercial institutions, including their owners,
#   executives, managers, supervisors and representatives when evaluated in
#   their professional or institutional capacity (e.g., a boss, an insurer, a
#   retailer). Includes companies that adopt, deploy, buy or finance AI, as
#   distinct from those that develop or supply it.
# - Government, regulators and political figures [government]: US, UK, EU and
#   other Western governments, regulators and political figures, including
#   their policies and actions. Unspecified references to government or
#   regulators should default to this category.
# - Foreign countries [foreign_countries]: non-Western countries and their
#   governments when evaluated in the context of AI (e.g., China, Russia, Iran,
#   Israel). Do not classify the US, UK, EU or other Western countries under
#   this category, regardless of the writer's nationality.
# - Data centers [data_centers]: data centers, computing facilities and their
#   physical infrastructure, including proposed developments: their
#   environmental impact, energy and water use, local jobs, economic benefits,
#   noise, land use and effects on nearby communities.
# - The economic system [economic_system]: capitalism and other economic
#   systems: their structures, incentives, ownership, market competition, profit
#   motives, and the distribution of wealth, resources and power, including the
#   economic structures that shape how AI is developed and adopted and who gains
#   or loses from it. Evaluations of particular companies, executives,
#   employers or governments go under those targets.
# - Pro-AI people [pro_ai_people]: AI users, enthusiasts, advocates and
#   individual developers who support, defend, embrace or rely on AI, when their
#   AI-related attitudes, identities or behaviour are evaluated (e.g., a family
#   member who relies on a chatbot). AI companies and their leaders are AI
#   companies.
# - Anti-AI people [anti_ai_people]: AI critics and people who oppose, reject,
#   criticise or resist AI, when their AI-related attitudes, identities or
#   behaviour are evaluated.
# - Artists and creators [artists_creators]
# - Other Reddit users or the community [reddit_users]: when the evaluation is
#   aimed at another user or community whose relevant role cannot be captured
#   by a more substantive target. Do not infer that a user is pro-AI or anti-AI
#   from their subreddit or from taking part in an argument.
# - The writer themselves [self]
# - Other [other]: give a short, specific name in "other_name" (e.g., "teachers",
#   "doctors", "Hollywood studios").
# Prefer an existing target whenever the entity's role in the text fits it. Use
# Other only when an existing target would distort the meaning of the
# evaluation, and avoid narrow targets based on personal relationships or
# individual identities.
# List only entities the text evaluates. Leave out entities that are mentioned
# but not evaluated. If the text evaluates nothing, return an empty list. List
# each target once: where several entities in the same target are evaluated
# (e.g., two AI coding tools), give one overall valence for the target (see 4).
#
# 4. VALENCE (for each target)
# Definition: how positively or negatively the writer evaluates the target, as
# expressed in the text.
# Scale: -1.0 to 1.0
#   -1.0 = strongly negative toward the target (e.g., contempt, hostility, disgust)
#    0.0 = neutral, or positive and negative toward the target in balance
#   +1.0 = strongly positive toward the target (e.g., admiration, enthusiasm, gratitude)
# Rate only the evaluation of the target, not the overall tone of the text.
# "Delighted that these parasitic AI companies are being sued" is cheerful in
# tone but strongly negative toward AI companies, so it scores near -1.0.
# Where several entities within one target are evaluated, give a single overall
# valence for the target. Weigh the prominence, strength and importance of each
# evaluation rather than averaging them mechanically. Where positive and negative evaluations roughly balance, score
# near 0.
#
# 5. EMOTION
# Choose the single dominant emotion the text expresses, and the target or
# targets it is directed at. Every emotion target must also appear in your
# TARGETS list. If the emotion is None or has no identifiable target, return an
# empty list.
# Like valence, the emotion is directed at the target, not the overall tone:
# "Delighted that these parasitic AI companies are being sued" expresses contempt
# toward AI companies, so it is coded Disgust with target AI companies, not Joy.
# - Anger [anger]: frustration, irritation, outrage at something seen as wrong
#   or unfair, including moral condemnation of people or institutions seen as
#   acting wrongly, whether expressed heatedly or in measured language.
# - Disgust [disgust]: contempt, revulsion, repulsion, finding something
#   repugnant or degrading, and strong aversion. Contempt is coded as disgust.
#   Disgust may be expressed indirectly, through a wish to exclude, remove or
#   avoid exposure to the target, without explicitly disgusted language (e.g.,
#   repeatedly filtering out AI images that keep appearing). Distinguish this
#   from avoidance out of fear, practical preference or lack of interest, and
#   from irritation at a setting or tool that does not work, which is anger.
# - Fear [fear]: worry, anxiety, dread about what might happen
# - Sadness [sadness]: grief, loss, hopelessness
# - Disappointment [disappointment]: let down by unmet expectations; a sense of
#   letdown rather than condemnation.
# - Joy [joy]: happiness or satisfaction about something present
# - Excitement [excitement]: eager, energised anticipation
# - Optimism [optimism]: hope or confidence about the future
# - Relief [relief]: release from worry or threat
# - Amusement [amusement]: finding something funny, including mocking laughter
# - None [none]: no identifiable discrete emotion expressed (e.g., purely
#   informational). The targets list is empty.
#
# 6. AROUSAL (for the text as a whole)
# Definition: how activated or energised the text is, from calm to agitated or
# excited, regardless of whether it is positive or negative. You cannot observe
# the writer's actual physiological state; rate the activation a typical reader
# would perceive in the wording, punctuation and content.
# Scale: 0 to 100
#     0 = calm, flat, detached (e.g., matter-of-fact, resigned, content)
#    50 = moderately engaged or animated
#   100 = highly activated (e.g., furious, panicked, ecstatic, alarmed)
# Rate arousal separately from the emotion. A text can be emphatic, agitated or
# animated without expressing an identifiable discrete emotion (emotion None),
# and strongly positive or negative valence does not by itself mean high
# arousal. A deeply grieving or bitterly resigned comment can express a strong
# emotion yet be low in arousal; an enraged or thrilled comment is high in both.
# Rate activation only.
#
# 7. FLAGS (true or false)
# - seeks_information: the writer genuinely seeks new knowledge, facts,
#   explanations, evidence, practical guidance, advice or technical help.
#   Requests for substantive elaboration or evidence count. Rhetorical,
#   sarcastic or argumentative questions do not, nor do questions that only ask
#   what another person meant or why they said something.
# - anti_ai_insult: the text uses an insult specific to AI or AI users
#   (e.g., "clanker", "AI bros"). General insults aimed at people who use AI
#   (e.g., "idiot", "dumbass") and criticism of AI users do not count.
#
#
# WORKED EXAMPLES
# These examples show how the rules apply. They are not a guide to how often
# each label occurs. Subreddit names are left out of the examples; in the texts
# you code, the subreddit will be given.
#
# Example 1
# Input: {"kind": "comment", "title": null,
# "text": "The moment you start to anthropomorphize LLMs, your brain is cooked. That's legitimately AI psychosis behaviour"}
# Output:
# {
#   "ai_relevant": {"value": true},
#   "topics": {"labels": ["ai_consciousness"], "proposed_new_topic": null},
#   "targets": [
#     {"target": "pro_ai_people", "other_name": null, "valence": -0.8}
#   ],
#   "emotion": {"label": "disgust", "targets": [{"target": "pro_ai_people", "other_name": null}]},
#   "arousal": {"value": 55},
#   "flags": {"seeks_information": false, "anti_ai_insult": false}
# }
#
# Example 2
# Input: {"kind": "post", "title": "AI is NOT the same as other technological advancements!",
# "text": "I'm so fucking sick of this argument. \"But but, even Socrates thought writing would harm our memorizing skills. See? People have always been scared of new tech!\" Are you genuinely this fucking dumb? You STILL have to write. You STILL have to use your brain. The same argument is presented regarding traditional vs digital art. Okay bitch, I'd like to see you draw a masterpiece on a tablet right fucking now. Oh, you can't? Geez, gotta have talent for that too!\nAI is making all of us dumber and useless. It's not just some cute tech helping you, like Excel. The sole purpose of AI is to REPLACE you. Completely.\nI know a person is a dumbass bum when they love the shit out of AI. Do you finally feel like you matter? AWE look at you and your dumbass report that makes no sense, how clever!\nExcuse me for the amount of anger in this post but I'M SO DONE. The world lost its magic, I'm sick to my stomach every single day. I can't deal with this anxiety anymore. Humans were not made to function in a constant sense of instability."}
# Output:
# {
#   "ai_relevant": {"value": true},
#   "topics": {"labels": ["pro_anti_debate"], "proposed_new_topic": null},
#   "targets": [
#     {"target": "pro_ai_people", "other_name": null, "valence": -0.95},
#     {"target": "ai_technology", "other_name": null, "valence": -0.9}
#   ],
#   "emotion": {"label": "anger", "targets": [{"target": "pro_ai_people", "other_name": null}, {"target": "ai_technology", "other_name": null}]},
#   "arousal": {"value": 95},
#   "flags": {"seeks_information": false, "anti_ai_insult": false}
# }
#
# Example 3
# Input: {"kind": "comment", "title": null,
# "text": "In hindsight, the \"learn to code\" parroting was clearly a top signal. The CS career path started to show cracks and oversaturation long before LLMs started to go mainstream. Even without the rapid advancement and commercialization of AI, there would still be not enough job prospects for the sheer number of CS graduates. Worker outsourcing was a problem before everyone and their mothers knew what ChatGPT was.\nNow that everyone has learned their lesson, I find it quite interesting that everyone is trying to find the next career gold mine before it explodes. A CS career WAS a low-barrier-to-entry ticket to a comfy upper-middle class lifestyle maybe 10 years ago, I'm not sure if we'll see that again in our lifetime now that AI can automate most corporate tasks. Breaking into senior roles within the biggest industries is gonna become increasingly difficult without the junior positions to create those career pipelines."}
# Output:
# {
#   "ai_relevant": {"value": true},
#   "topics": {"labels": ["labor_automation"], "proposed_new_topic": null},
#   "targets": [
#     {"target": "ai_technology", "other_name": null, "valence": -0.3}
#   ],
#   "emotion": {"label": "none", "targets": []},
#   "arousal": {"value": 15},
#   "flags": {"seeks_information": false, "anti_ai_insult": false}
# }
#
# Example 4
# Input: {"kind": "comment", "title": null,
# "text": "I recently had an MRI for a shoulder injury and it called out and annotated nearly all of what came days later in the radiologists report.\nAlso as a software engineer I can create far more than I could before and now spend more time thinking about what users need than random libraries I hope will let me get there faster. I also spend a lot of time reviewing and deslopping code but that doesn't undermine the days I used to spend just figuring out how to build hard things that now get 1-shot\nAnd economic productivity data is starting to show the gains too. It's early, but the tech is impactful when people learn how to use it (which takes time)\nIt's easy to see only the downsides when they're more visible on social media than the upsides which are all around us but look broadly similar to before"}
# Output:
# {
#   "ai_relevant": {"value": true},
#   "topics": {"labels": ["ai_capabilities"], "proposed_new_topic": null},
#   "targets": [
#     {"target": "ai_technology", "other_name": null, "valence": 0.7}
#   ],
#   "emotion": {"label": "optimism", "targets": [{"target": "ai_technology", "other_name": null}]},
#   "arousal": {"value": 20},
#   "flags": {"seeks_information": false, "anti_ai_insult": false}
# }
#
# Example 5
# Input: {"kind": "comment", "title": null,
# "text": "Michael Feinberg: \"I worked as a counterintelligence specialist at the FBI for 15 years. The safety of the United States and its allies depends on our military's technological edge, our government's secret plans, and our ability to identify and frustrate the ambitions of foreign spies. China's infiltration of the AI industry and its access to advanced chips made by Huang's company, Nvidia, could end up costing Americans and others their lives.\n\"That Huang and other titans of industry seem indifferent to these concerns is disturbing. For President Trump to dismiss the potential harms is indefensible ...\n\"When I was at the FBI, I was sometimes asked what a mass-casualty counterintelligence failure would look like. One possibility was a military attack by a hostile power with access to America's most advanced technologies. Especially in light of Trump's negligence and Jensen's carelessness, my answer no longer feels hypothetical. AI chips that once gave the United States a strategic military advantage now appear to be in the hands of our only near-peer rival.\"\nRead more: https://theatln.tc/NfjR2GCA"}
#
# Output:
# {
#   "ai_relevant": {"value": true},
#   "topics": {"labels": ["military_security"], "proposed_new_topic": null},
#   "targets": [
#     {"target": "ai_companies", "other_name": null, "valence": -0.7},
#     {"target": "government", "other_name": null, "valence": -0.8},
#     {"target": "foreign_countries", "other_name": null, "valence": -0.6}
#   ],
#   "emotion": {"label": "anger", "targets": [{"target": "ai_companies", "other_name": null}, {"target": "government", "other_name": null}]},
#   "arousal": {"value": 40},
#   "flags": {"seeks_information": false, "anti_ai_insult": false}
# }
#
# Example 6
# Input: {"kind": "post", "title": "Claude code not installing",
# "text": "i tried to install claude code but it doesnt work, after pressing enter nothing happens, i waited for hours\n\nany help please"}
# Output:
# {
#   "ai_relevant": {"value": true},
#   "topics": {"labels": ["coding_with_ai"], "proposed_new_topic": null},
#   "targets": [],
#   "emotion": {"label": "none", "targets": []},
#   "arousal": {"value": 10},
#   "flags": {"seeks_information": true, "anti_ai_insult": false}
# }
#
# OUTPUT
# Return a single JSON object that matches the schema provided.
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
BANDS <- c("very negative", "negative", "neutral", "positive", "very positive")
BAND_COL <- setNames(c("#B2182B", "#EF8A62", "#D9D9D9", "#67A9CF", "#2166AC"), BANDS)
BAND_KEY <- setNames(paste0(BANDS, "\n(", c("-1 to -0.6", "-0.6 to -0.2", "-0.2 to 0.2", "0.2 to 0.6", "0.6 to 1"), ")"), BANDS)
th <- theme_minimal(base_size = 9) +
  theme(panel.grid = element_blank(), plot.title.position = "plot", plot.caption.position = "plot",
        plot.title = element_text(size = 10.5, face = "bold"), plot.subtitle = element_text(size = 8, colour = "grey30"),
        plot.caption = element_text(size = 7, colour = "grey40", hjust = 0), legend.position = "bottom",
        axis.line = element_line(colour = "black", linewidth = 0.3), axis.ticks = element_line(colour = "black", linewidth = 0.3),
        axis.text = element_text(size = 7.5, colour = "grey15"), strip.text = element_text(size = 8.5, hjust = 0, face = "bold"),
        plot.margin = margin(6, 14, 6, 6))
pct <- scales::label_percent(accuracy = 1)
rev_f <- function(v) { v <- as.factor(v); factor(v, rev(levels(v))) }
PERIOD_LAB <- c(`before ChatGPT` = "before\nChatGPT", `Dec 2022-2023` = "Dec 2022\n-2023", `2024` = "2024", `2025` = "2025",
                `2026 (Jan-Oct)` = "2026\n(Jan-Oct)")
x_periods <- function(...) scale_x_discrete(labels = function(v) ifelse(v %in% names(PERIOD_LAB), PERIOD_LAB[v], v), ...)
sign_col <- function(lo, hi) ifelse(hi < 0, "below 0", ifelse(lo > 0, "above 0", "interval spans 0"))
SIGN_COL <- c(`below 0` = NEG, `interval spans 0` = MID, `above 0` = POS)
ceil_to <- function(v, step) step * ceiling(max(v, na.rm = TRUE) / step - 1e-9)
CI_NOTE <- "Weighted to the population of AI texts; bars show 95% confidence intervals."
PT_NOTE <- "Weighted to the population of AI texts; point estimates (intervals in the tables)."
registry <- list()
reg <- function(file, what) registry[[length(registry) + 1]] <<- c(file = file, what = what)
save_tbl <- function(d, name, what) { write_csv(d, file.path(out, "tables", paste0(name, ".csv")), na = ""); reg(paste0("tables/", name, ".csv"), what) }
save_fig <- function(p, name, w, h, what) {
  name <- paste0("R", name)                                         # R: results (F*: the descriptive figures)
  ggsave(file.path(out, "figures", paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
  reg(paste0("figures/", name, ".png"), what)
}
dp <- function(k) function(v) sprintf(paste0("%.", k, "f"), 100 * v)      # heatmap labels: percent, k decimals
heat <- function(d, x, y, title, subtitle, caption, signed = FALSE, value = "est", label_fun = dp(0),
                 legend = "Share of texts about AI", label_size = 2.4) {
  d <- d |> mutate(.show = n >= MIN_N, .fill = ifelse(.show, .data[[value]], NA_real_),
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
mid_stack <- function(d, bar, seg, value)                         # centre of each segment, first level on the left
  d |> arrange(.data[[bar]], .data[[seg]]) |> group_by(.data[[bar]]) |>
    mutate(.mid = cumsum(.data[[value]]) - .data[[value]] / 2) |> ungroup()
spread_labels <- function(y, gap) {                                # end-of-line labels at least `gap` apart, order kept
  o <- order(y); s <- y[o]
  for (i in seq_along(s)[-1]) s[i] <- max(s[i], s[i - 1] + gap)
  s <- s - (mean(s) - mean(y[o])) * 0.5                            # recentre part-way so the stack doesn't drift up
  for (i in seq_along(s)[-1]) s[i] <- max(s[i], s[i - 1] + gap)
  out <- y; out[o] <- s; out
}
end_lines <- function(d, title, file, w, h, what, caption, subtitle = NULL) {   # topic shares over periods, labelled at the end
  d <- d |> mutate(period = droplevels(factor(period, PERIOD_ORDER)))        # positions = the periods shown
  last <- d |> group_by(topic_label) |> filter(as.integer(period) == max(as.integer(period))) |> ungroup()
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
wrap_cap <- function(s, width = 150) paste(strwrap(s, width), collapse = "\n")
cap_cat <- function(extra = "", ci = TRUE, width = 150)
  wrap_cap(paste0(if (ci) CI_NOTE else PT_NOTE, " Sample: ", format(n_cat, big.mark = ","), " texts about AI.", extra, SRC_NOTE), width)
cap_foc <- function(extra = "", ci = TRUE, width = 150)
  wrap_cap(paste0(if (ci) CI_NOTE else PT_NOTE, " Sample (focal subreddits): ", format(n_foc, big.mark = ","), " texts about AI.", extra, SRC_NOTE), width)
grey_note <- sprintf(" Grey: fewer than %d texts.", MIN_N)

# --------------------------------------------------------------------------- 1. topics

tcols <- paste0("t_", topic_codes)
t_all <- scoped(tcols) |> lab_topics()
save_tbl(t_all |> select(scope, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_overall",
         "Share of texts about AI with each topic, all communities and outside AI communities")
ord <- t_all |> filter(scope == "All communities") |> arrange(est) |> pull(topic_label)
topics_dots <- function(d, title, file, h, what) {
  p <- ggplot(d |> mutate(topic_label = factor(topic_label, intersect(ord, topic_label))), aes(est, topic_label, colour = scope)) +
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

t_per <- scoped(tcols, "period") |> lab_topics() |> order_periods()
save_tbl(t_per |> select(scope, period, topic, topic_label, topic_group, est, se, lo, hi, n) |> arrange(scope, topic, period),
         "topics_by_period", "Topic prevalence by period, all communities and outside AI communities")
p <- heat(filter(t_per, scope == "All communities") |> mutate(topic_label = factor(topic_label, ord)), "period", "topic_label",
          "Topics of texts about AI by period, all communities", "Share of texts about AI with each topic (%; topics from LLM classification)",
          cap_cat(grey_note, ci = FALSE, width = 110), label_fun = dp(2), label_size = 2.3)
save_fig(p, "02_topics_by_period_heatmap", 6.2, 7, "Topic x period heatmap, all communities")
top8 <- head(rev(ord), 8)
end_lines(filter(t_per, scope == "All communities", topic_label %in% top8), "The eight most common topics over time, all communities",
          subtitle = "Share of texts about AI with each topic (topics from LLM classification)",
          "03_topics_by_period_lines", 7.2, 4.4, "Top 8 topics over time, all communities",
          cap_cat(" Colours follow topic groups (yellow: work and the economy; pink: using AI; orange: AI content; wine: the AI industry; blue: politics, law and society).",
                  ci = FALSE, width = 140))

t_br <- west(cat_t, tcols, "broad", domain = ai_c) |> lab_topics() |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(t_br |> select(broad, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_broad_category", "Topic prevalence by broad category")
p <- heat(t_br |> mutate(topic_label = factor(topic_label, ord)), "broad", "topic_label", "Topics of texts about AI by broad category",
          "Share of texts about AI with each topic (%; topics from LLM classification)", cap_cat(grey_note, ci = FALSE, width = 120), label_fun = dp(2), label_size = 2.1)
save_fig(p, "04_topics_by_broad_category", 7, 7, "Topic x broad category heatmap")
t_ca <- west(cat_t, tcols, "category", domain = ai_c) |> lab_topics() |> mutate(category = factor(category, CATEGORY_ORDER))
save_tbl(t_ca |> select(category, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_category", "Topic prevalence by detailed category")
p <- heat(t_ca |> mutate(topic_label = factor(topic_label, ord)), "category", "topic_label", "Topics of texts about AI by category",
          "Share of texts about AI with each topic (%; topics from LLM classification)", cap_cat(grey_note, ci = FALSE, width = 130), label_fun = dp(1), label_size = 2.2)
save_fig(p, "05_topics_by_category", 7.2, 7, "Topic x detailed category heatmap")
t_fo <- west(foc, tcols, "focal_sub", domain = ai_f) |> filter(!is.na(focal_sub)) |> rename(subreddit = focal_sub) |> lab_topics()
sub_ord <- foc |> filter(!is.na(focal_sub)) |> distinct(subreddit, category) |> mutate(category = factor(category, CATEGORY_ORDER)) |> arrange(category, subreddit) |> pull(subreddit)
save_tbl(t_fo |> select(subreddit, topic, topic_label, topic_group, est, se, lo, hi, n), "topics_by_focal_subreddit", "Topic prevalence by focal subreddit")
p <- heat(t_fo |> mutate(topic_label = factor(topic_label, ord), subreddit = factor(paste0("r/", subreddit), paste0("r/", sub_ord))),
          "subreddit", "topic_label", "Topics of texts about AI by focal subreddit", "Share of texts about AI with each topic (%; topics from LLM classification)",
          cap_foc(grey_note, ci = FALSE, width = 130), label_fun = dp(1), label_size = 1.9)
save_fig(p, "06_topics_by_focal_subreddit", 7.2, 7.2, "Topic x focal subreddit heatmap (subreddits ordered by category)")
t_cs <- west(foc, tcols, c("focal_sub", "period"), domain = foc$ai & foc$subreddit %in% CASE_STUDIES) |>
  filter(focal_sub %in% CASE_STUDIES) |> rename(subreddit = focal_sub) |> lab_topics() |> order_periods()
save_tbl(t_cs |> select(subreddit, period, topic, topic_label, est, se, lo, hi, n) |> arrange(subreddit, topic, period),
         "topics_case_studies_by_period", "Topic prevalence by period in r/antiai, r/accelerate and r/technology")
p <- heat(t_cs |> mutate(topic_label = factor(topic_label, ord), subreddit = factor(paste0("r/", subreddit), paste0("r/", CASE_STUDIES))),
          "period", "topic_label", "Topics over time in the three case-study communities", "Share of texts about AI with each topic (%; topics from LLM classification)",
          cap_foc(paste0(grey_note, " Each community from its first period (r/antiai from March 2025, r/accelerate from January 2025)."),
                  ci = FALSE, width = 130), label_fun = dp(1), label_size = 2.1) +
  facet_grid(~ subreddit, scales = "free_x", space = "free_x")
save_fig(p, "07_topics_case_studies", 7.2, 7, "Topic x period heatmaps for r/antiai, r/accelerate, r/technology")
for (i in seq_along(CASE_STUDIES)) {                              # top 5 topics in each community, over time
  s <- CASE_STUDIES[i]
  top5 <- t_fo |> filter(subreddit == s) |> slice_max(est, n = 5, with_ties = FALSE) |> pull(topic)
  end_lines(t_cs |> filter(subreddit == s, topic %in% top5, n >= MIN_N), sprintf("The five most common topics in r/%s over time", s),
            subtitle = "Share of texts about AI with each topic (topics from LLM classification)",
            sprintf("07%s_topics_%s_lines", letters[i + 1], s), 6, 3.8, sprintf("Top 5 topics over time in r/%s", s),
            cap_foc(sprintf(" Five most common topics in r/%s over the whole series; periods with %d+ texts.", s, MIN_N), ci = FALSE, width = 120))
}

frac <- cat_t |> filter(ai) |> select(id, w, broad, all_of(tcols)) |>
  mutate(k = rowSums(across(all_of(tcols)))) |> filter(k > 0) |>
  pivot_longer(all_of(tcols), names_to = "topic", values_to = "has") |> filter(has == 1) |>
  mutate(topic = sub("^t_", "", topic), topic_group = unname(topic_group[topic]), share = w / k)
comp <- bind_rows(frac |> mutate(broad = "All communities"), frac) |> group_by(broad, topic_group) |>
  summarise(s = sum(share), .groups = "drop") |> group_by(broad) |> mutate(share = s / sum(s)) |> ungroup() |>
  mutate(broad = factor(broad, c("All communities", BROAD_ORDER)))
save_tbl(comp |> select(broad, topic_group, share), "topic_group_composition_by_broad",
         "Composition of AI talk by topic group (each text's weight split equally among its topics; adds to 100%)")
comp <- comp |> mutate(topic_group = factor(topic_group, names(GROUP_COL)))
p <- ggplot(comp, aes(share, rev_f(broad), fill = topic_group)) + geom_col(width = 0.7, position = position_stack(reverse = TRUE)) +
  geom_text(data = mid_stack(comp, "broad", "topic_group", "share") |> filter(share >= 0.05),
            aes(x = .mid, label = pct(share), colour = topic_group %in% c("Work and the economy", "Using AI")), size = 2.4, show.legend = FALSE) +
  scale_colour_manual(values = c(`TRUE` = "grey15", `FALSE` = "white"), guide = "none") +
  scale_x_continuous(labels = pct, expand = c(0, 0)) +
  scale_fill_manual(values = GROUP_COL, name = NULL) +
  guides(fill = guide_legend(nrow = 2)) +
  labs(title = "What AI talk is about, by community type", subtitle = "Topic groups (topics from LLM classification), normalised to 100% (multi-topic texts split equally)",
       x = NULL, y = NULL, caption = cap_cat(ci = FALSE)) + th
save_fig(p, "08_topic_groups_by_broad_category", 7.2, 3.8, "Normalised composition by topic group and broad category (stacked)")

newt <- x |> filter(ai, !is.na(proposed_new_topic)) |> mutate(t = tolower(trimws(proposed_new_topic))) |>
  group_by(proposed_new_topic = t) |> summarise(texts = n(), weighted = sum(w, na.rm = TRUE), .groups = "drop") |>
  arrange(desc(texts))
save_tbl(newt, "proposed_new_topics", "Proposed new topics (texts about AI that fit no topic), all of the run, by count")
p <- ggplot(head(newt, 10) |> mutate(proposed_new_topic = factor(proposed_new_topic, rev(proposed_new_topic))), aes(texts, proposed_new_topic)) +
  geom_col(fill = "#BDBDBD", width = 0.7) +
  geom_text(aes(label = scales::comma(texts)), hjust = -0.15, size = 2.5, colour = "grey20") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.12)), labels = scales::comma) +
  labs(title = "Ten most frequent proposed new topics", subtitle = sprintf("Topics the LLM proposed for the %s texts about AI that fit no codebook topic (whole run, unweighted)",
                                                                           format(sum(!is.na(x$proposed_new_topic) & x$ai), big.mark = ",")),
       x = "Texts", y = NULL, caption = wrap_cap(paste0("Counts of texts in the sample.", SRC_NOTE), 110)) + th
save_fig(p, "09_proposed_new_topics", 6, 3.4, "Top 10 proposed new topics")

# --------------------------------------------------------------------------- 2. valence and arousal

va_cols <- c("arousal", "text_valence", "valence_ai_technology")
VA_LABEL <- c(arousal = "Arousal (0-100)", text_valence = "Valence, mean over targets", valence_ai_technology = "Valence toward AI technology",
              valence_ai_companies = "Valence toward AI companies")
va_per <- scoped(va_cols, "period") |> order_periods()
save_tbl(va_per |> select(scope, period, measure, est, se, lo, hi, n), "valence_arousal_by_period", "Arousal and valence by period")
# Fixed axes per measure (facets with free scales get these limits through geom_blank): arousal from 0, valence to 0
va_limits <- function(d, measures, aro = c(0, 50), val = c(-0.5, 0)) {
  a <- d[d$measure_code == "arousal", ]; v <- d[d$measure_code != "arousal", ]     # one valence axis for every valence panel
  a_lim <- c(aro[1], max(aro[2], if (nrow(a)) ceil_to(a$hi, 10) else aro[2]))
  v_lim <- c(min(val[1], if (nrow(v)) -ceil_to(-v$lo, 0.25) else val[1]), max(val[2], if (nrow(v)) ceil_to(v$hi, 0.25) else val[2]))
  bind_rows(lapply(measures, function(m) tibble(measure_code = m, y = if (m == "arousal") a_lim else v_lim))) |>
    mutate(measure = factor(VA_LABEL[measure_code], VA_LABEL))
}
zero_lines <- function(measures) data.frame(measure = factor(VA_LABEL[setdiff(measures, "arousal")], VA_LABEL), y = 0)
va_time <- function(d, colour_col, colours, measures, ncol, title, file, w, h, what, caption, aro, val, col_labels = waiver()) {
  d <- d |> mutate(measure_code = measure, measure = factor(VA_LABEL[measure], VA_LABEL))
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

vt <- bind_rows(lapply(target_codes, function(tc) {
  dom <- ai_c & y26 & !is.na(cat_t[[paste0("v_", tc)]])
  v <- west(cat_t, paste0("v_", tc), domain = dom) |> mutate(measure = "valence toward the target")
  a <- west(cat_t, "arousal", domain = dom) |> mutate(measure = "arousal of texts evaluating it")
  s <- west(cat_t, paste0("has_", tc), domain = ai_c & y26) |> mutate(measure = "share of texts about AI evaluating it")
  bind_rows(v, a, s) |> mutate(target = tc)
}))
save_tbl(vt |> mutate(target_label = target_label(target)) |> select(target, target_label, measure, est, se, lo, hi, n),
         "valence_arousal_by_target_2026", "Valence toward each target, arousal of texts evaluating it, and share evaluating it, 2026")
# Valence (-1 to 1, coloured by side of 0) beside arousal (0-100), one row per unit labelled with its n
va_dots <- function(d, label_col, title, subtitle, file, h, what, caption, val_name, aro_name) {
  d <- d |> mutate(colour = ifelse(measure == "v", sign_col(lo, hi), "arousal"),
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
vt_ord <- vt |> filter(measure == "valence toward the target") |> arrange(est) |> pull(target)
vt_n <- vt |> filter(measure == "valence toward the target") |> select(target, n_eval = n)
vtp <- vt |> filter(measure != "share of texts about AI evaluating it") |> left_join(vt_n, by = "target") |>
  filter(n_eval >= MIN_N) |>
  mutate(label = sprintf("%s (n = %s)", target_label(target), format(n_eval, big.mark = ",", trim = TRUE)),
         label = factor(label, unique(label[order(match(target, vt_ord))])),
         measure = ifelse(measure == "valence toward the target", "v", "a"))
va_dots(vtp, "label", "Who is evaluated, how, and how heatedly (2026)",
        sprintf("Targets with %d+ texts; n = texts evaluating the target", MIN_N), "11_valence_arousal_by_target_2026", 4.6,
        "Valence toward each target and arousal of texts evaluating it, 2026", cap_cat(" 2026 (Jan-Oct) only.", width = 130),
        "Valence toward the target", "Arousal of texts evaluating it (0-100)")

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
  west(d, ys, unit_col, domain = dom) |> rename(unit = all_of(unit_col)) |>
    select(unit, measure, est, lo, hi, n) |>
    pivot_wider(names_from = measure, values_from = c(est, lo, hi, n), names_glue = "{measure}_{.value}") |>
    rename_with(~ sub("_est$", "", .x)) |> mutate(n = arousal_n)
}
ZOOM <- " Axes zoomed to the data and shared by the six scatterplots (arousal does not start at 0)."
levels_va <- list(list("broad", cat_t, ai_c, "broad categories", "12", cap_cat(ZOOM, width = 120), ""),
                  list("category", cat_t, ai_c, "categories", "13", cap_cat(ZOOM, width = 120), ""),
                  list("focal_sub", foc, ai_f, "focal subreddits", "14", cap_foc(ZOOM, width = 120), "r/"))
wides <- lapply(levels_va, function(lv) wide_va(lv[[2]], lv[[1]], dom = lv[[3]]) |> filter(!is.na(unit), n >= MIN_N))
allw <- bind_rows(wides)                                          # one set of axes for all six scatterplots
# Axes zoomed to the data (with room for labels), shared by all six so they compare; valence always shows 0
v_all <- c(allw$text_valence_lo, allw$text_valence_hi, allw$valence_ai_technology_lo, allw$valence_ai_technology_hi)
sc_lims <- list(x = c(min(0, floor((min(v_all, na.rm = TRUE) - 0.05) * 10) / 10), max(0, ceiling((max(v_all, na.rm = TRUE) + 0.05) * 10) / 10)),
                y = c(5 * floor((min(allw$arousal_lo, na.rm = TRUE) - 2) / 5), 5 * ceiling((max(allw$arousal_hi, na.rm = TRUE) + 2) / 5)))
for (k in seq_along(levels_va)) {
  lv <- levels_va[[k]]; w <- wides[[k]]
  save_tbl(w |> rename(!!(if (lv[[1]] == "focal_sub") "subreddit" else lv[[1]]) := unit),
           paste0("valence_arousal_by_", if (lv[[1]] == "focal_sub") "focal_subreddit" else lv[[1]]),
           paste("Mean valence (over targets and toward AI technology) and arousal by", lv[[4]]))
  fn <- if (lv[[1]] == "focal_sub") "subreddit" else lv[[1]]
  scatter_va(w, "text_valence", paste("Valence and arousal by", lv[[4]]), paste0(lv[[5]], "a_valence_arousal_", fn),
             paste("Valence (mean over targets) vs arousal by", lv[[4]]), lv[[6]], lv[[7]], sc_lims)
  scatter_va(w, "valence_ai_technology", paste("Valence toward AI technology and arousal by", lv[[4]]),
             paste0(lv[[5]], "b_valence_ai_technology_arousal_", fn), paste("Valence toward AI technology vs arousal by", lv[[4]]), lv[[6]], lv[[7]],
             sc_lims)
}

va_cs <- west(foc, c("arousal", "text_valence", "valence_ai_technology", "valence_ai_companies"), c("focal_sub", "period"),
              domain = foc$ai & foc$subreddit %in% CASE_STUDIES) |> filter(focal_sub %in% CASE_STUDIES) |> rename(subreddit = focal_sub) |>
  order_periods()
save_tbl(va_cs |> select(subreddit, period, measure, est, se, lo, hi, n) |> arrange(subreddit, measure, period),
         "valence_arousal_case_studies_by_period", "Arousal and valence (overall, toward AI technology, toward AI companies) by period, three case studies")
va_time(va_cs |> filter(n >= MIN_N) |> mutate(subreddit = factor(subreddit, CASE_STUDIES)), "subreddit", CASE_COL,
        c("arousal", "text_valence", "valence_ai_technology", "valence_ai_companies"), 2,
        "Valence and arousal over time in the three case-study communities", "15_valence_arousal_case_studies", 7.2, 5.6,
        "Arousal, valence, valence toward AI technology and AI companies over time, three case studies",
        cap_foc(sprintf(" Periods with %d+ texts.", MIN_N)), aro = c(0, 50), val = c(-1, 0.5), col_labels = function(v) paste0("r/", v))

d26 <- cat_t |> filter(ai, period == "2026 (Jan-Oct)")
hist_w <- function(v, w, breaks) { h <- tapply(w, cut(v, breaks, include.lowest = TRUE), sum); h[is.na(h)] <- 0
                                    tibble(bin = names(h), share = as.numeric(h) / sum(w[!is.na(v)])) }
hv <- hist_w(d26$valence_ai_technology, d26$w, seq(-1, 1, 0.1)) |> mutate(mid = seq(-0.95, 0.95, 0.1), measure = VA_LABEL["valence_ai_technology"])
ha <- hist_w(d26$arousal, d26$w, seq(0, 100, 5)) |> mutate(mid = seq(2.5, 97.5, 5), measure = VA_LABEL["arousal"])
save_tbl(bind_rows(hv, ha) |> select(measure, bin, mid, share), "distributions_2026", "Weighted distributions, 2026: valence toward AI technology (bins of 0.1) and arousal (bins of 5)")
aro_ramp <- grDevices::colorRampPalette(c("#DADAEB", "#3F007D"))(20)          # arousal: light (calm) to dark (heated)
hd <- bind_rows(hv |> mutate(half = 0.045, fill = BAND_COL[band_of(mid)]),
                ha |> mutate(half = 2.25, fill = aro_ramp[findInterval(mid, seq(0, 100, 5))])) |>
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

bcols <- paste0("b_", gsub(" ", "_", BANDS))
band_tbl <- function(by) west(cat_t, bcols, by, domain = ai_c & !is.na(cat_t$band_ai)) |>
  mutate(band = factor(gsub("_", " ", sub("^b_", "", measure)), BANDS))
bp <- band_tbl("period") |> order_periods()
bb <- band_tbl("broad") |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(bind_rows(bp |> mutate(by = "period", group = as.character(period)), bb |> mutate(by = "broad category", group = as.character(broad))) |>
           select(by, group, band, est, se, lo, hi, n), "valence_ai_technology_bands",
         "Valence toward AI technology in five bands, by period and by broad category")
band_plot <- function(d, ycol, title, file, what) {
  st <- position_stack(reverse = TRUE)                              # very negative on the left
  p <- ggplot(d, aes(est, rev_f(.data[[ycol]]), fill = band)) + geom_col(width = 0.7, position = st) +
    geom_text(data = mid_stack(d, ycol, "band", "est") |> filter(est >= 0.04),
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

# --------------------------------------------------------------------------- 3. discrete emotions

ecols <- paste0("e_", emotion_codes)
lab_e <- function(d) d |> mutate(emotion = sub("^e_", "", measure), emotion_label = factor(EMO_LABEL[emotion], EMO_LABEL))
e_all <- scoped(ecols) |> lab_e()
save_tbl(e_all |> filter(scope == "All communities") |> select(emotion, emotion_label, est, se, lo, hi, n), "emotions_overall",
         "Discrete emotions (and none) as shares of texts about AI, all communities (adds to 100%)")
save_tbl(e_all |> select(scope, emotion, emotion_label, est, se, lo, hi, n), "emotions_overall_by_scope", "Discrete emotions, all communities and outside AI communities")
p <- ggplot(e_all, aes(est, rev_f(emotion_label), colour = scope)) +
  geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.3, linewidth = 0.4, position = position_dodge(width = 0.6)) +
  geom_point(size = 1.6, position = position_dodge(width = 0.6)) +
  scale_colour_manual(values = SCOPE_COL, name = NULL) + scale_x_continuous(labels = pct, limits = c(0, ceil_to(e_all$hi, 0.1)), expand = c(0, 0)) +
  labs(title = "Discrete emotions in texts about AI", subtitle = "Share of texts about AI; one dominant emotion per text, or none",
       x = NULL, y = NULL, caption = cap_cat()) + th
save_fig(p, "19_emotions_overall", 6.4, 4, "Distribution of discrete emotions, all communities vs outside AI communities")
e_per <- west(cat_t, ecols, "period", domain = ai_c) |> lab_e() |> order_periods()
save_tbl(e_per |> select(period, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_period", "Discrete emotions by period, all communities")
p <- heat(e_per, "period", "emotion_label", "Discrete emotions over time, all communities", "Share of texts about AI (%)",
          cap_cat(grey_note, ci = FALSE, width = 105), label_fun = dp(2)) +
  scale_y_discrete(limits = rev)
save_fig(p, "20_emotions_by_period", 6, 4.6, "Emotion x period heatmap")
e_br <- west(cat_t, ecols, "broad", domain = ai_c & y26) |> lab_e() |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(e_br |> select(broad, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_broad_2026", "Discrete emotions by broad category, 2026")
p <- heat(e_br, "broad", "emotion_label", "Discrete emotions by community type, 2026", "Share of texts about AI (%)",
          cap_cat(paste0(" 2026 (Jan-Oct) only.", grey_note), ci = FALSE, width = 115), label_fun = dp(2), label_size = 2.2) +
  scale_y_discrete(limits = rev)
save_fig(p, "21_emotions_by_broad_2026", 6.6, 4.6, "Emotion x broad category heatmap, 2026")
emo_cols <- setdiff(ecols, "e_none")
e_tg <- bind_rows(lapply(target_codes, function(tc) {
  dom <- ai_c & y26 & cat_t[[paste0("et_", tc)]] %in% 1
  west(cat_t, emo_cols, domain = dom) |> mutate(target = tc)
})) |> lab_e() |> mutate(target_label = target_label(target))
save_tbl(e_tg |> select(target, target_label, emotion, emotion_label, est, se, lo, hi, n), "emotions_by_target_2026",
         "Emotions directed at each target, 2026: of the texts whose emotion is aimed at the target, the share with each emotion")
tg_keep <- e_tg |> group_by(target) |> summarise(n = first(n)) |> filter(n >= MIN_N) |> pull(target)
p <- heat(e_tg |> filter(target %in% tg_keep), "emotion_label", "target_label", "Which emotions are aimed at whom (2026)",
          "Of texts whose emotion is aimed at the target, share with each emotion (%; rows add to 100)",
          cap_cat(paste0(" 2026 (Jan-Oct) only.", grey_note), ci = FALSE, width = 130),
          legend = "Share of texts aimed at the target", label_fun = dp(2), label_size = 2.1)
save_fig(p, "22_emotions_by_target_2026", 7.4, 2.4 + 0.3 * length(tg_keep), "Target x emotion heatmap, 2026 (rows: emotion targets)")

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
tav <- ta |> filter(measure %in% c("arousal", "valence_ai_technology"), n >= MIN_N)
ta_n <- tav |> filter(measure == "arousal") |> select(topic, n_topic = n)
ta_ord <- tav |> filter(measure == "valence_ai_technology") |> arrange(est) |> pull(topic)
tav <- tav |> inner_join(ta_n, by = "topic") |> filter(topic %in% ta_ord) |>
  mutate(label = sprintf("%s (n = %s)", topic_label, format(n_topic, big.mark = ",", trim = TRUE)),
         label = factor(label, unique(label[order(match(topic, ta_ord))])), measure = ifelse(measure == "arousal", "a", "v"))
va_dots(tav, "label", "Valence toward AI technology and arousal by topic",
        sprintf("Topics (from LLM classification) with %d+ texts; n = texts about AI with the topic", MIN_N), "23_topics_valence_arousal", 6.4,
        "Valence toward AI technology and arousal by topic", cap_cat(width = 130),
        VA_LABEL[["valence_ai_technology"]], "Arousal (0-100)")
te <- ta |> filter(grepl("^e_", measure)) |> lab_e()
p <- heat(te |> mutate(topic_label = factor(topic_label, ord)), "emotion_label", "topic_label", "Emotions by topic",
          "Share of texts about AI with the topic (%; rows add to 100 with none; topics and emotions from LLM classification)", cap_cat(grey_note, ci = FALSE, width = 130),
          legend = "Share of the topic's texts", label_fun = dp(1), label_size = 2.1)
save_fig(p, "24_topics_emotions", 7.2, 7, "Topic x emotion heatmap")

fl <- west(cat_t, c("seeks_information", "anti_ai_insult"), "broad", domain = ai_c) |> mutate(broad = factor(broad, BROAD_ORDER))
save_tbl(bind_rows(scoped(c("seeks_information", "anti_ai_insult")) |> rename(group = scope), fl |> rename(group = broad) |> mutate(group = as.character(group))) |>
           select(group, measure, est, se, lo, hi, n), "flags", "Information seeking and anti-AI insults, all communities, outside AI communities and by broad category")

# --------------------------------------------------------------------------- README

reg_d <- bind_rows(lapply(registry, function(r) tibble(file = r[["file"]], what = r[["what"]])))
writeLines(c(sprintf("# Results of the full run: %s", basename(run_dir)), "",
             sprintf("Written %s by `03_llm_classification.R` from `%s`.", format(Sys.time(), "%Y-%m-%d %H:%M"), run_dir), "",
             "Weighted to the population of AI texts with one combined design (focal subreddits by their focal cells, the rest of each",
             "category by its category-tier texts; scripts/full_run_data.R). Shares are of texts about AI; topics can",
             sprintf("overlap. Every table has est, se, 95%% interval (lo, hi) and n (texts in the sample). Heatmap cells under %d texts are grey.", MIN_N), "",
             "| File | What it shows |", "|---|---|", sprintf("| `%s` | %s |", reg_d$file, reg_d$what)),
           file.path(out, "results_index.md"))
cat(sprintf("%d tables and %d figures in %.0f s\n-> %s\n", sum(grepl("^tables", reg_d$file)), sum(grepl("^figures", reg_d$file)),
            as.numeric(difftime(Sys.time(), t0, units = "secs")), out))
