"""Test P in PLAN-5.md, section 9: the shared points' links find documents, test M's reranker orders them.

uv run python scripts/small.py --config configs/pilot.yaml [--part 0]     (after reranker.py and shared.py)

Scored queries are kept, so a stopped run can continue.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from reranker import BEFORE, RerankerExperiment

from mcr.config import load_config
from mcr.metrics import bootstrap_ci, paired_diff_ci, recall_at_k
from mcr.process import in_own_process
from mcr.report import GROUPS, query_scores
from mcr.runs import load_run, load_scores


class SmallExperiment(RerankerExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.links = f"N-only-{config['shared']['decide']}"

    def rerank_links(self, part):
        """Rerank what the links alone found for this part's queries, AND queries first."""
        if self.path(f"P-part-{part}").exists():
            return
        queries = sorted(self.split(part)[2], key=lambda q: not q.type.startswith("AND"))
        chosen, name = self._report_m(part), f"P-scored-{part}"
        first = load_scores(self.path(f"{self.links}-part-{part}"))
        known = {}
        for line in self._partial(f"M-scored-{part}").read_text().splitlines():
            row = json.loads(line)
            known[row["query"]] = dict(zip(row["docs"], row["scores"]))
        found = {id: list(scores) for id, scores in first.items()}
        self._score_lists(name, self._model(part, chosen["check"]), queries, found, known)
        self.save(f"P-part-{part}", self._mixed(name, first, queries, chosen["weight"]))

    def compare(self):
        """Score the finished parts against the full index, and apply the rules."""
        parts = [p for p in range(self.settings["parts"]) if self.path(f"P-part-{p}").exists()]
        runs = {"P-reranked": {}, "M-reranked": {}, "links alone": {}}
        for part in parts:
            runs["P-reranked"] |= load_run(self.path(f"P-part-{part}"))
            runs["M-reranked"] |= load_run(self.path(f"M-part-{part}"))
            runs["links alone"] |= load_run(self.path(f"{self.links}-part-{part}"))
        runs[BEFORE] = {id: d for id, d in load_run(self.path(BEFORE)).items() if id in runs["P-reranked"]}
        seed, margin, result = self.config["seed"], self.how["margin"], {}
        for group in GROUPS:
            scores = {
                name: {
                    k: list(
                        query_scores(
                            run, self.queries, self.gold, group, lambda g, r, k=k: recall_at_k(g, r, k)
                        ).values()
                    )
                    for k in (20, 50, 100, 300)
                }
                for name, run in runs.items()
            }
            if not scores[BEFORE][100]:
                continue
            result[group] = {"queries": len(scores[BEFORE][100])}
            for name, found in scores.items():
                result[group][name] = {f"recall@{k}": float(np.mean(v)) for k, v in found.items()}
                result[group][name]["recall@100 95% interval"] = bootstrap_ci(found[100], seed)[1:]
            for other in ("M-reranked", BEFORE, "links alone"):
                result[group][f"P minus {other}"] = {
                    f"at {k}": paired_diff_ci(scores["P-reranked"][k], scores[other][k], seed)
                    for k in (20, 50, 100)
                }
        both = [result[group] for group in ("AND", "ALL")]
        verdict = {
            "can replace the full index": all(g["P minus M-reranked"]["at 100"][1] > -margin for g in both),
            "beats J-trained": all(g[f"P minus {BEFORE}"]["at 100"][1] > 0 for g in both),
        }
        out = Path("results") / f"{self.config['name']}-small.json"
        out.write_text(json.dumps({"parts": parts, "verdict": verdict, "groups": result}, indent=1))
        for group, entry in result.items():
            recall = ", ".join(f"{name} {entry[name]['recall@100']:.3f}" for name in runs)
            gaps = "; ".join(
                f"minus {other} " + "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * v for v in gap["at 100"]))
                for other, gap in ((o, entry[f"P minus {o}"]) for o in ("M-reranked", BEFORE, "links alone"))
            )
            print(f"{group} ({entry['queries']}): {recall}; P {gaps}")
        print(f"parts {parts}, verdict: {verdict}; saved to {out}")


def run_stage(config, stage, *args):
    getattr(SmallExperiment(config), stage)(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", nargs="+", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    for part in args.part if args.part is not None else range(config["train"]["parts"]):
        in_own_process(run_stage, config, "rerank_links", part)
        in_own_process(run_stage, config, "compare")


if __name__ == "__main__":
    main()
