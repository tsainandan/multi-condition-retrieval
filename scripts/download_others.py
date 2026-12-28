"""Fetch the two datasets of PLAN-6.md, ProSearch and LIMIT, and check every file's hash.

Both are CC BY 4.0. Of ProSearch only the method paragraphs are fetched, as in its paper's main experiments.
"""

import urllib.request
from pathlib import Path

from mcr.data import sha256_of

SOURCE = "https://huggingface.co/datasets/{}/resolve/{}/{}"
DATASETS = {
    "prosearch": (
        "kg4sci/ProSearch",
        "7f9d68bfa9744c3cea5c18460af72676b8e09cbb",
        {
            "cell_culture/paragraphs.json": "5aa876b85622acf49b32b5e921dd5160798e547a176aa7f53a2f120351b5d787",
            "cell_culture/qrels_stage1.json": "f783ac81cbed6c319b65e9127e5d58ba2408c8e0cc6936d6033a8144843bf200",
            "cell_culture/queries_raw.json": "690c2ff74e76a342d787f614cd6ef11f5d430cfcc348dedd391779617cb310c1",
            "electrochemistry/paragraphs.json": "0edc9a8875ff134d6af89a1c3c3304a8bbac159e0ae45336446619685728ed3c",
            "electrochemistry/qrels_stage1.json": "f52222a2bb4fcd4de9920893d4ce623456e493ec51da3dd53e7bfe80f411c91e",
            "electrochemistry/queries_raw.json": "93b60996eb90ff8094bca6ea43fce5a268451a357d61a4e5b12b0859f83d8a98",
            "immunotechnology/paragraphs.json": "86634a639c52beee98cc1a4f75be9aa6a11812760231211e2994e975423094f0",
            "immunotechnology/qrels_stage1.json": "516d64f28d74b94f51cb5cd30a5177bf85430c2b275f8fd4c14ad9c470c3170b",
            "immunotechnology/queries_raw.json": "d2209ea1677560e2df2ab4db35d06beb1d7c14496b804956159e11d171b6091c",
            "inorganic_materials/paragraphs.json": "fe66cae41ceebaad4b63a49d95f7b6dcfab8987580376a646ce6234b6d18cae4",
            "inorganic_materials/qrels_stage1.json": "5c9d5532628db9e6a779cd9709a3b5cfa5386633c55993c58a9f697dbc817597",
            "inorganic_materials/queries_raw.json": "3836772ad8a5b6c57b235e2d3a21bf576c715dda3f720922dc0164e4330fee17",
            "organic_synthesis/paragraphs.json": "47a2574dca0c2224464008504e32b9070923f70daf9d14745a4bb95eb7568685",
            "organic_synthesis/qrels_stage1.json": "0acff7cd94373708d7adb1eb13505e9e8cffba11ac5980d76031e4d899b5dc78",
            "organic_synthesis/queries_raw.json": "601dc2574e18f91014910eacb115dc17d0e326758a24f60621101953cfe929c1",
            "polymer_materials/paragraphs.json": "0a927a4d0e94688d9a1dc7439dec87b9fb0ffe1d10e4ec0f6ca2a8be7ec14896",
            "polymer_materials/qrels_stage1.json": "6f7a96e553c4410a6cedb7378228d994ab040d9e8b0ace43f3e8ef53a40ab125",
            "polymer_materials/queries_raw.json": "510e0385a67ee25f0611b42019b3b2b3ed3ae7691385dd94466dbbdddc36cc5b",
        },
    ),
    "limit": (
        "orionweller/LIMIT",
        "215834026c13176e520b3bc9d0a055099537ef99",
        {
            "corpus.jsonl": "10209a6916e029c199676caec3349cb925e2a74451161899c30c36e1b9032f82",
            "qrels.jsonl": "a4f9b25b694623c240c6499fb8d8a4896355db9c840f29bd14580d0d4100ea89",
            "queries.jsonl": "1ead4c54487728173aa1433778a2ab0f4cf1cf8aeeedb886c05238b32d818594",
        },
    ),
}


def main():
    for folder, (name, version, files) in DATASETS.items():
        for file, expected in files.items():
            path = Path("data") / folder / file
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                print(f"downloading {name} {file}", flush=True)
                urllib.request.urlretrieve(SOURCE.format(name, version, file), path)
            found = sha256_of(path)
            if found != expected:
                raise SystemExit(f"{path} has the wrong hash: {found}")
        print(f"{folder}: all {len(files)} hashes are correct")


if __name__ == "__main__":
    main()
