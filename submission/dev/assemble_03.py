"""Assembles submission/03_llm_classification.R: dev/03_part1.R (sections 1-4), with the prompt reproduced verbatim as
comments, followed by scripts/09_results.R from its 'labels, colours, theme' section (section 5).
Run from the repo folder after changing either: python submission/dev/assemble_03.py"""
import pathlib
root = pathlib.Path(__file__).resolve().parents[2]
part1 = (root / "submission/dev/03_part1.R").read_text(encoding="utf-8")
prompt = (root / "docs/LLM_Prompt_v2_no_reasoning.md").read_text(encoding="utf-8").rstrip("\n").split("\n")
part1 = part1.replace("#@PROMPT@", "\n".join(("# " + l).rstrip() for l in prompt))
res = (root / "scripts/09_results.R").read_text(encoding="utf-8").split("\n")
start = next(i for i, l in enumerate(res) if l.startswith("# ---") and "labels, colours, theme" in l)
body = "\n".join(res[start:])
body = body.replace("Written %s by `scripts/09_results.R` from `%s`.", "Written %s by `03_llm_classification.R` from `%s`.")
(root / "submission/03_llm_classification.R").write_text(part1 + "\n" + body, encoding="utf-8")
print("wrote submission/03_llm_classification.R:", (part1 + body).count("\n") + 1, "lines")
