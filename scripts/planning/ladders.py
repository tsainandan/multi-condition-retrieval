"""Do documents get found more often if they also name the bigger boxes they belong to? (PLAN-16.md)

uv run python scripts/planning/ladders.py      (about 8 minutes, needs the GPU)

A first look with simple ladders that need no model: a year leads to its decade and century, a country to its region
and continent, as the United Nations group them. The steps that a document's facts lead to, and that it doesn't name
itself, are written after its title. Test J's model for part 0 then stores a random sixteenth of all documents and the
correct ones again, and today's search looks for the same searches in both versions. Nothing is trained or chosen.
"""

import json
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/planning")

from reader import ReaderExperiment
from run import DEVICE
from unsaid import full_text, said, telling

from mcr.config import load_config
from mcr.embed import build_index
from mcr.fast import Vectors
from mcr.metrics import guessed_recall, paired_diff_ci
from mcr.models import WordEmbedder
from mcr.reader import Reader, read_documents

SHARE, PART, OUT = 16, 0, Path("results/plan16-ladders.json")

# Region: countries and the words for what comes from them.
PLACES = {
    "East Africa, Africa": "Burundi Comoros Djibouti Eritrea Eritrean Ethiopia Ethiopian Kenya Kenyan Madagascar Malawi "
    "Mauritius Mozambique Reunion Réunion Rwanda Rwandan Seychelles Somalia Somali Tanzania Tanzanian Uganda Ugandan "
    "Zambia Zimbabwe Zimbabwean",
    "Central Africa, Africa": "Angola Angolan Cameroon Chad Congo Congolese Gabon",
    "North Africa, Africa": "Algeria Algerian Egypt Egyptian Libya Libyan Morocco Moroccan Sudan Sudanese Tunisia Tunisian",
    "Southern Africa, Africa": "Botswana Eswatini Lesotho Namibia South_Africa South_African Swaziland",
    "West Africa, Africa": "Benin Burkina_Faso Gambia Ghana Ghanaian Guinea-Bissau Ivory_Coast Liberia Mali Mauritania "
    "Niger Nigeria Nigerian Senegal Senegalese Sierra_Leone Togo",
    "Caribbean, North America": "Bahamas Barbados Cuba Cuban Dominica Dominican_Republic Grenada Haiti Haitian Jamaica "
    "Jamaican Puerto_Rico Trinidad",
    "Central America, North America": "Belize Costa_Rica El_Salvador Guatemala Honduras Mexico Mexican Nicaragua Panama",
    "South America": "Argentina Argentine Bolivia Bolivian Brazil Brazilian Chile Chilean Colombia Colombian Ecuador "
    "Guyana Paraguay Peru Peruvian Suriname Uruguay Venezuela Venezuelan",
    "North America": "Canada Canadian United_States American Alaska Greenland",
    "Central Asia, Asia": "Kazakhstan Kyrgyzstan Tajikistan Turkmenistan Uzbekistan",
    "East Asia, Asia": "China Chinese Hong_Kong Japan Japanese Korea Korean Mongolia Taiwan Taiwanese",
    "Southeast Asia, Asia": "Brunei Cambodia Indonesia Indonesian Laos Malaysia Malaysian Myanmar Burma Philippines "
    "Filipino Singapore Thailand Thai Vietnam Vietnamese",
    "South Asia, Asia": "Afghanistan Bangladesh Bangladeshi Bhutan India Indian Iran Iranian Maldives Nepal Nepalese "
    "Pakistan Pakistani Sri_Lanka",
    "Western Asia, Asia": "Armenia Azerbaijan Cyprus Iraq Iraqi Israel Israeli Jordan Kuwait Lebanon Lebanese Oman Qatar "
    "Saudi_Arabia Syria Syrian Turkey Turkish Yemen",
    "Eastern Europe, Europe": "Belarus Bulgaria Bulgarian Czech Hungary Hungarian Moldova Poland Polish Romania Romanian "
    "Russia Russian Slovakia Ukraine Ukrainian",
    "Northern Europe, Europe": "Britain British Denmark Danish England Estonia Finland Finnish Iceland Ireland Irish "
    "Latvia Lithuania Norway Norwegian Scotland Scottish Sweden Swedish United_Kingdom Wales",
    "Southern Europe, Europe": "Albania Bosnia Croatia Greece Greek Italy Italian Malta Montenegro Portugal Portuguese "
    "Serbia Serbian Slovenia Spain Spanish",
    "Western Europe, Europe": "Austria Austrian Belgium Belgian France French Germany German Luxembourg Netherlands Dutch "
    "Switzerland Swiss",
    "Oceania": "Australia Australian New_Zealand",
    "Melanesia, Oceania": "Fiji New_Caledonia Papua_New_Guinea Solomon_Islands Vanuatu",
    "Micronesia, Oceania": "Guam Kiribati Marshall_Islands Nauru Palau",
    "Polynesia, Oceania": "Samoa Tonga Tuvalu Hawaii Tahiti",
}
BIGGER = {place.replace("_", " "): steps for steps, places in PLACES.items() for place in places.split()}
PLACE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, BIGGER), key=len, reverse=True)) + r")\b")
YEAR = re.compile(r"\b(1[5-9]\d\d|20[0-2]\d)\b")


def ladder(text):
    """The steps above the years in the first 60 words and the places in the whole text, unless it names them."""
    steps = []
    for year in YEAR.findall(" ".join(text.split()[:60])):
        century = (int(year) - 1) // 100 + 1
        steps += [f"{year[:3]}0s", f"{century}{'st' if century == 21 else 'th'} century"]
    for place in PLACE.findall(text):
        steps += BIGGER[place].split(", ")
    return [step for step in dict.fromkeys(steps) if step.lower() not in text.lower()]


def with_ladder(text):
    title, rest = text.split("\n", 1)
    steps = ladder(rest)
    return f"{title}\n{', '.join(steps)}.\n{rest}" if steps else text


def main():
    assert ladder("A 1994 film shot in Kenya and Africa.") == ["1990s", "20th century", "East Africa"]
    assert ladder("A 2000 novel.") == ["2000s", "20th century"] and ladder("A bird.") == []
    start, e = time.time(), ReaderExperiment(load_config("configs/reader.yaml"), False)
    queries, (model, folder) = e.split(PART)[2], e._searcher(PART)
    some = np.random.default_rng([0, 16]).random(len(e.documents)) < 1 / SHARE
    correct = {doc for q in queries for doc in e.numbers(q)}
    places = np.union1d(np.flatnonzero(some), sorted(correct))
    embedder, limits = WordEmbedder(**model, device=DEVICE), e.config["indexes"]["words"]
    words, same = embedder.queries([q.text for q in queries]), {"same": Reader(1).to(DEVICE).eval()}

    def search(vectors, docs):
        ids = read_documents(same, words, vectors, docs, 1000, DEVICE)["today"][0].cpu().numpy()
        return {q.id: row for q, row in zip(queries, ids)}

    before = search(Vectors.of_index(folder), places)
    print(f"{len(places)} documents, {len(queries)} searches, {time.time() - start:.0f} s", flush=True)
    texts = {}
    with TemporaryDirectory(dir=Path(folder).parent) as pool:
        build_index(
            pool,
            lambda texts: embedder.documents(texts, limits["max_tokens"], limits["texts_per_batch"]),
            lambda i: [with_ladder(full_text(e.documents, int(places[i])))],
            n_docs=len(places),
            docs_per_block=e.config["docs_per_block"],
            settings={"model": model, "text": "with ladders"},
        )
        after = {id: places[row] for id, row in search(Vectors.of_index(pool), range(len(places))).items()}
    print(f"stored and searched again, {time.time() - start:.0f} s", flush=True)

    out = {"documents": len(places), "searches": len(queries), "recall@100, before, after and gain": {}}
    for type in ("AND", "ONE", "OR", "NOT", ""):
        own = [q for q in queries if q.type.startswith(type)]
        pair = [
            [guessed_recall(e.gold[q.id], run[q.id].tolist(), 100, SHARE) for q in own]
            for run in (after, before)
        ]
        row = [np.mean(pair[1]), np.mean(pair[0]), *paired_diff_ci(*pair, 0)]
        out["recall@100, before, after and gain"][type or "ALL"] = [round(100 * float(x), 1) for x in row]
        print(f"{type or 'ALL':4s}", len(own), *out["recall@100, before, after and gain"][type or "ALL"])

    groups = {}
    near = max(1, 100 // SHARE)  # the first 100 of all documents are about the first 6 of a sixteenth
    for q in queries:
        if q.type == "OR":
            continue
        for doc in e.numbers(q):
            text = texts.setdefault(doc, full_text(e.documents, doc))
            old, new = said(text), said(with_ladder(text))
            conditions = [telling(c) for c in (q.conditions[:-1] if q.type == "NOT" else q.conditions)]
            missing = [sum(not c <= words for c in conditions) for words in (old, new)]
            name = (
                "said all along" if not missing[0]
                else "the ladder says one more" if missing[1] < missing[0] else "still unsaid"
            )  # fmt: skip
            found = []
            for run in (before, after):
                order = list(run[q.id])
                wrong = (
                    sum(d not in e.gold[q.id] for d in order[: order.index(doc)]) if doc in order else 9999
                )
                found.append(wrong < near)
            groups.setdefault(name, []).append(found)
    out["correct documents, share near the top before and after"] = {
        name: [len(rows), *(round(100 * float(x), 1) for x in np.mean(rows, axis=0))]
        for name, rows in groups.items()
    }
    for name, row in out["correct documents, share near the top before and after"].items():
        print(f"{name:28s}", *row)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    main()
