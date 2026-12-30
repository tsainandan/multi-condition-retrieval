"""Do the three trained models and LateOn as published agree on the words of a search? (PLAN-16.md)

uv run python scripts/planning/same_words.py      (about a minute, needs the GPU)

The plan trains one set of silent vectors for the words of LateOn as published, and uses it with all three models of
test J. That only works if they give the words of a search nearly the same vectors.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")

from reader import ReaderExperiment
from run import DEVICE

from mcr.config import load_config
from mcr.models import WordEmbedder


def main():
    e = ReaderExperiment(load_config("configs/reader.yaml"), False)
    texts = [q.text for q in e.queries][::8]
    published = WordEmbedder(**e.plain, device=DEVICE).queries(texts)
    out = {"searches": len(texts)}
    for part in range(3):
        own = WordEmbedder(**e._searcher(part)[0], device=DEVICE).queries(texts)
        same = np.concatenate([(a * b).sum(1) for a, b in zip(published, own)])
        other = np.concatenate([(a * np.roll(b, 1, axis=0)).sum(1) for a, b in zip(published, own)])
        out[f"part {part}"] = {
            "same word, average similarity": round(float(same.mean()), 3),
            "same word, lowest 5%": round(float(np.quantile(same, 0.05)), 3),
            "the word next to it, average": round(float(other.mean()), 3),
        }
    print(json.dumps(out, indent=1))
    Path("results/plan16-same-words.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
