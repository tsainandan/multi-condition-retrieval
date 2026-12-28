"""The single run on QUEST's test set: B10, LateOn, and LateOn reranked (PLAN-2.md, section 14).

uv run python scripts/final.py --config configs/test.yaml --final

Stopped runs can continue.
"""

import argparse

from words import WordExperiment

from mcr.config import load_config

# B10 needs keywords and chunks. No split queries, and no other baselines.
NEEDED = {"chunks": ("B3", None)}
NEEDED_MERGES = {"B8": ["B1", "B3"]}


class FinalExperiment(WordExperiment):
    baselines = NEEDED
    merges = NEEDED_MERGES

    def run(self):
        self.bm25()
        self.index("chunks")
        self.fuse()
        self.words("words")
        self.rerank()
        self.rerank_run("rerank-words", "D-words", "E-reranked", reuse=["B10"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--final", action="store_true", help="needed to open the test set")
    args = parser.parse_args()
    FinalExperiment(load_config(args.config), final=args.final).run()


if __name__ == "__main__":
    main()
