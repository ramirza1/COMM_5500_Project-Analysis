"""Shared helpers for the analysis scripts in this repo.

Copied from reddit-ai-politicization scripts/common.py (commit 4ebd68a, 5 Dec 2026): only the helpers
02_topics.py needs, unchanged, plus load_issues() (from that repo's 06_issue_counts.py).

- Paths come from config/paths.yaml (copy config/paths.example.yaml). Texts are read from `source_root`
  (the reddit-ai-politicization working folder); this repo writes to `work_root`.
- Subreddits come from config/subreddits.csv (rows with include = yes).
- The AI dictionary comes from config/keywords.csv (rows with include = yes): a copy of the list that
  defined the filtered dataset, used here only to flag texts that matched general AI terms alone.
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config"


# --------------------------------------------------------------------------- config

def load_paths(path: str | Path | None = None) -> dict[str, Path]:
    p = Path(path) if path else CONFIG / "paths.yaml"
    if not p.exists():
        raise SystemExit(f"{p} not found: copy config/paths.example.yaml to config/paths.yaml and edit it")
    with open(p, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return {k: Path(v) for k, v in raw.items() if v}


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(fh)]


def norm_sub(name: str) -> str:
    return name.strip().removeprefix("r/").removeprefix("/r/").lower()


def load_subreddits(path: Path | None = None, only: list[str] | None = None) -> list[dict]:
    # REDDIT_AI_SUBREDDITS_CSV: another list (the tests use a copy whose fixtures predate some series starts)
    import os
    path = path or Path(os.environ.get("REDDIT_AI_SUBREDDITS_CSV") or CONFIG / "subreddits.csv")
    rows = [r for r in read_csv_rows(path) if r.get("include", "").lower() == "yes"]
    if only:
        want = {norm_sub(s) for s in only}
        rows = [r for r in rows if norm_sub(r["subreddit"]) in want]
        missing = want - {norm_sub(r["subreddit"]) for r in rows}
        if missing:
            raise SystemExit(f"Not in subreddits.csv with include = yes: {', '.join(sorted(missing))}")
    return rows



# --------------------------------------------------------------------------- dictionaries

@dataclass
class Term:
    term: str
    pattern: str          # RE2 / Python syntax, as written in keywords.csv
    case_sensitive: bool
    rule: str             # "counts alone" | "needs context word" | "separate measure"
    kind: str

    @property
    def regex(self) -> str:
        """The pattern with its case setting built in, so terms can be combined."""
        return self.pattern if self.case_sensitive else f"(?i:{self.pattern})"


@dataclass
class Dictionary:
    alone: list[Term] = field(default_factory=list)
    context_terms: list[Term] = field(default_factory=list)
    separate: list[Term] = field(default_factory=list)
    context_words: list[str] = field(default_factory=list)
    fingerprint: str = ""                                     # changes whenever an included row changes
    watch: list[str] = field(default_factory=list)            # new terms that get their own check sample

    @staticmethod
    def _join(terms: list[Term]) -> str | None:
        return "|".join(f"(?:{t.regex})" for t in terms) or None

    @property
    def alone_re(self) -> str | None:
        return self._join(self.alone)

    @property
    def context_terms_re(self) -> str | None:
        return self._join(self.context_terms)

    @property
    def context_words_re(self) -> str | None:
        if not self.context_words:
            return None
        # each word is a stem: "generat" covers generate, generated, generative; "image" covers images
        return r"(?i)\b(?:" + "|".join(map(re.escape, self.context_words)) + r")\w*"

    @property
    def separate_re(self) -> str | None:
        return self._join(self.separate)


def load_dictionary(path: Path | None = None) -> Dictionary:
    d = Dictionary()
    words: set[str] = set()
    h = hashlib.sha256()
    for r in read_csv_rows(path or CONFIG / "keywords.csv"):
        if r.get("include", "").lower() != "yes":
            continue
        h.update("|".join(r.get(k, "") for k in ("term", "pattern", "case_sensitive", "rule")).encode() + b"\n")
        if r.get("source", "").lower().startswith("recall check"):
            d.watch.append(r["term"])
        t = Term(r["term"], r["pattern"], r.get("case_sensitive", "").lower().startswith("yes"),
                 r.get("rule", "").lower(), r.get("kind", ""))
        if t.rule.startswith("needs context"):
            m = re.search(r"\(([^)]*)\)", t.rule)
            if m:
                words.update(w.strip().lower() for w in m.group(1).split("|") if w.strip())
            d.context_terms.append(t)
        elif t.rule.startswith("separate"):
            d.separate.append(t)
        else:
            d.alone.append(t)
    d.context_words = sorted(words)
    d.fingerprint = h.hexdigest()[:8]
    return d


def match(arr: pa.Array, pattern: str | None) -> np.ndarray:
    """RE2 regex search on a string column -> numpy bool (null text = no match)."""
    if pattern is None:
        return np.zeros(len(arr), dtype=bool)
    return pc.fill_null(pc.match_substring_regex(arr, pattern), False).to_numpy(zero_copy_only=False)



def load_issues(path: Path) -> dict[str, str]:
    """Keyword category -> one regex (its terms joined, each with its own case setting), from config/issues.csv."""
    parts: dict[str, list[str]] = defaultdict(list)
    for r in read_csv_rows(path):
        if r.get("include", "").lower() != "yes" or not r.get("pattern"):
            continue
        pat = r["pattern"] if r.get("case_sensitive", "").lower().startswith("yes") else f"(?i:{r['pattern']})"
        parts[r["issue"]].append(f"(?:{pat})")
    return {issue: "|".join(p) for issue, p in parts.items()}


# --------------------------------------------------------------------------- bots and scope

# Text of bot and moderator boilerplate (AutoModerator replies and similar)
BOT_TEXT_RE = re.compile(r"(?i)\bI am a bot\b|this action was performed automatically|beep boop|"
                         r"contact the moderators of this subreddit|\bthis is an automated\b")


def load_bot_ids(work_root: Path) -> set[str]:
    """Ids of bot and template texts found by 01b_bot_texts.py (empty if it has not been run)."""
    p = Path(work_root) / "bots" / "latest" / "bot_ids.parquet"
    if not p.exists():
        return set()
    return set(pq.read_table(p, columns=["id"])["id"].to_pylist())


# --------------------------------------------------------------------------- what is addressable (05 -> 09, 17)
# In an AI community every post and comment is about AI by the community's own definition, so its whole content can
# be extracted (05_ai_texts.py --whole-communities); elsewhere only the keyword matches are. The `ai` flag is kept
# on every text, so the keyword-matched subset can always be taken again.
WHOLE_CATEGORY = "AI communities"


def series_start(row: dict) -> str:
    """First month (YYYY-MM) of a subreddit's series, from config/subreddits.csv, or "" for the whole window.
    01 and 02 leave earlier months out when they build; 09 and 17 also drop them from the working set, in case
    it was built before the start was set."""
    return (row.get("series_start") or "").strip()


def whole_extracted(texts_dir: Path, sub: str) -> bool:
    """True if 05 extracted every post and comment of this subreddit (not only its keyword matches)."""
    import json
    try:
        info = json.loads((Path(texts_dir) / f"{norm_sub(sub)}.json").read_text())
    except (OSError, ValueError):
        return False
    return info.get("scope") == "whole"


def text_scope(texts_dir: Path, row: dict, scope: str, keyword_only: set[str]) -> str:
    """'whole' (every text read) or 'keywords' (only the AI matches) for one subreddit in 09 or 17.
    whole needs: --scope whole, an AI community, not named in --keyword-only, and 05 run with --whole-communities."""
    sub = row["subreddit"]
    if (scope == "whole" and row.get("category", "") == WHOLE_CATEGORY and norm_sub(sub) not in keyword_only
            and whole_extracted(texts_dir, sub)):
        return "whole"
    return "keywords"

