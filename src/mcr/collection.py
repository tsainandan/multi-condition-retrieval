"""A searchable collection on disk (PLAN-7.md): texts in SQLite, word vectors, keywords and links.

Each collection is one folder. `info.json` is written last, so a half-built folder is never searched.
"""

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import torch

from mcr.fast import Keywords, Links, Vectors, build_links, link_documents
from mcr.files import find_files, passages_of

SCHEMA = """
CREATE TABLE passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, file TEXT NOT NULL, title TEXT NOT NULL, place TEXT NOT NULL, text TEXT NOT NULL,
    first INTEGER NOT NULL, count INTEGER NOT NULL
);
CREATE INDEX passages_of_file ON passages (file);
CREATE TABLE files (path TEXT PRIMARY KEY, size INTEGER NOT NULL, modified INTEGER NOT NULL);
"""


class Collection:
    """What the search needs. A passage's place is its position in the order of their numbers."""

    def __init__(self, folder, model, device):
        self.folder = Path(folder)
        if not (self.folder / "info.json").exists():
            raise FileNotFoundError(f"there is no finished collection in {folder}")
        self.info = json.loads((self.folder / "info.json").read_text())
        if self.info["model"] != model:
            raise ValueError(f"{folder} was built with {self.info['model']}, not with {model}")
        self._db = connect(self.folder)
        rows = self._db.execute("SELECT id, first, count FROM passages ORDER BY id").fetchall()
        rows = np.array(rows, dtype=np.int64).reshape(-1, 3)
        self.ids = rows[:, 0]
        self.vectors = Vectors(
            self.folder / self.info["vectors"], self.info["offset"], self.info["dim"], rows[:, 1], rows[:, 2]
        )
        self.keywords = Keywords.load(self.folder / "keywords")
        self.links = self._links(device) if (self.folder / "links").exists() else None

    def __len__(self):
        return len(self.ids)

    def passages(self, places):
        """Title, place, text and file of each of these passages, in the given order."""
        ids = [int(self.ids[place]) for place in places]
        marks = ",".join("?" * len(ids))
        rows = self._db.execute(
            f"SELECT id, title, place, text, file FROM passages WHERE id IN ({marks})", ids
        )
        found = {id: dict(zip(("title", "place", "text", "file"), row)) for id, *row in rows}
        return [found[id] for id in ids]

    def texts(self, places):
        """What the models read."""
        return [reading(p["title"], p["text"], self.info["reads_title"]) for p in self.passages(places)]

    def _links(self, device):
        """Links are stored by passage number. Those of removed passages are left out."""
        points, point, passage = Links.read(self.folder / "links")
        # A table is much smaller here than sorting tens of millions of links.
        place_of = np.full(max(self.ids.max(initial=0), passage.max(initial=0)) + 1, -1, dtype=np.int32)
        place_of[self.ids] = np.arange(len(self.ids))
        places = place_of[passage]
        kept = places >= 0
        if not kept.all():
            point, places = point[kept], places[kept]
        return Links(points, point, places, device)


def connect(folder):
    return sqlite3.connect(Path(folder) / "passages.db", check_same_thread=False)


def reading(title, text, reads_title):
    return f"{title}\n{text}" if reads_title and title else text


def import_index(folder, documents, index_folder, model, reads_title):
    """Make a collection from documents whose vectors are already stored. The vectors stay where they are.

    `documents` gives a title, place and text for each document, in the order of the index.
    """
    folder, index_folder = Path(folder), Path(index_folder)
    built_with = json.loads((index_folder / "settings.json").read_text())["model"]["name"]
    if built_with != model:
        raise ValueError(f"{index_folder} was built with {built_with}, not with {model}")
    vectors = Vectors.of_index(index_folder)
    partial = folder.with_name("partial_" + folder.name)
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        db = connect(partial)
        db.executescript(SCHEMA)
        spans = zip(vectors.first.tolist(), vectors.count.tolist())
        rows = (
            (i, "", d["title"], d["place"], d["text"], *next(spans, (0, 0))) for i, d in enumerate(documents)
        )
        n = db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)", rows).rowcount
        if n != len(vectors.count):
            raise ValueError(f"got {n} documents for an index of {len(vectors.count)}")
        db.commit()
        write_keywords(partial, db, reads_title)
        db.close()
        info = {
            "model": model,
            "vectors": str(vectors.path.resolve()),
            "offset": vectors.offset,
            "dim": vectors.dim,
            "reads_title": reads_title,
            "source": None,
        }
        (partial / "info.json").write_text(json.dumps(info, indent=2))
        partial.rename(folder)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def write_keywords(folder, db, reads_title):
    """Index the words of every passage, in the order of their numbers."""
    rows = db.execute("SELECT title, text FROM passages ORDER BY id")
    Keywords.build(folder / "keywords", (reading(title, text, reads_title) for title, text in rows))


def update_folder(folder, source, embed, model, compare_all, links, passages_at_once=256, say=print):
    """Make the collection of a folder of files, or bring it up to date. Only new and changed files are read.

    `embed` returns the word vectors of each text. A stopped update keeps the files that were finished,
    but the collection can't be searched until a later update ends. Returns what was done.
    """
    folder, source = Path(folder), Path(source).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"there is no folder {source}")
    marker = folder / "building.json"
    known = next((p for p in (folder / "info.json", marker) if p.exists()), None)
    if known:
        info = json.loads(known.read_text())
        if info["source"] != str(source):
            raise ValueError(
                f"{folder.name} is the collection of {info['source'] or 'a dataset'}, not of {source}"
            )
        if info["model"] != model:
            raise ValueError(f"{folder} was built with {info['model']}, not with {model}")
        if known != marker:
            known.rename(marker)
    else:
        info = {"model": model, "vectors": "vectors.bin", "offset": 0, "dim": 0, "reads_title": True}
        info["source"] = str(source)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("passages.db*"):  # stopped before it was complete
            old.unlink()
        connect(folder).executescript(SCHEMA).connection.close()
        (folder / info["vectors"]).touch()
        marker.write_text(json.dumps(info, indent=2))

    db = connect(folder)
    paths, skipped = find_files(source)
    now = {str(path.relative_to(source)): (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}
    before = {path: (size, modified) for path, *(size, modified) in db.execute("SELECT * FROM files")}
    gone = [path for path in before if path not in now]
    changed = [path for path in now if path in before and before[path] != now[path]]
    with db:
        for path in gone + changed:
            db.execute("DELETE FROM passages WHERE file = ?", (path,))
            db.execute("DELETE FROM files WHERE path = ?", (path,))

    waiting, done = [], 0
    todo = [path for path in now if before.get(path) != now[path]]
    for number, path in enumerate(todo, 1):
        try:
            waiting.append((path, passages_of(source / path)))
        except (ValueError, OSError) as problem:
            skipped[path] = str(problem)
        if number == len(todo) or sum(len(passages) for _, passages in waiting) >= passages_at_once:
            _store(folder, db, info, waiting, now, embed)
            marker.write_text(json.dumps(info, indent=2))  # it now knows the size of a vector
            done += len(waiting)
            waiting = []
            if number < len(todo):
                say(f"{number:,} of {len(todo):,} files")
    if gone or changed or done or known == marker or not known:
        write_keywords(folder, db, info["reads_title"])
        _update_links(folder, db, info, compare_all, links)
    db.close()
    marker.write_text(json.dumps(info, indent=2))
    marker.rename(folder / "info.json")
    return {
        "new": sum(path not in before and path not in skipped for path in todo),
        "changed": sum(path not in skipped for path in changed),
        "removed": len(gone),
        "skipped": skipped,
    }


def _store(folder, db, info, files, stamps, embed):
    """Embed these files' passages together, then record them. A crash in between only wastes some space."""
    passages = [(path, p) for path, found in files for p in found]
    vectors = (
        embed([reading(p["title"], p["text"], info["reads_title"]) for _, p in passages]) if passages else []
    )
    with open(folder / info["vectors"], "ab") as file:
        for (path, p), found in zip(passages, vectors):
            found = np.asarray(found, dtype=np.float16)
            info["dim"] = found.shape[1]
            p["span"] = file.tell() // (2 * found.shape[1]), len(found)
            file.write(found.tobytes())
    with db:
        db.executemany(
            "INSERT INTO passages (file, title, place, text, first, count) VALUES (?, ?, ?, ?, ?, ?)",
            [(path, p["title"], p["place"], p["text"], *p["span"]) for path, p in passages],
        )
        db.executemany("INSERT INTO files VALUES (?, ?, ?)", [(path, *stamps[path]) for path, _ in files])


def _update_links(folder, db, info, compare_all, how):
    """Link what is new to the points that are there. The first time, learn the points."""
    rows = np.array(
        db.execute("SELECT id, first, count FROM passages ORDER BY id").fetchall(), dtype=np.int64
    )
    ids, first, count = rows.reshape(-1, 3).T
    vectors = Vectors(folder / info["vectors"], info["offset"], info["dim"], first, count)
    if not (folder / "links").exists():
        if len(ids) > compare_all:
            build_links(vectors, ids, folder, **how)
        return
    points, point, passage = Links.read(folder / "links")
    kept = np.isin(passage, ids)
    new = np.flatnonzero(~np.isin(ids, passage))  # numbers only grow, so new ones come last
    points = torch.from_numpy(points).to(how["device"])
    found = [(point[kept], passage[kept])]
    for start in range(0, len(new), 5000):
        places = new[start : start + 5000]
        own = np.concatenate(vectors.read(places))
        found.append(link_documents(own, np.repeat(ids[places], count[places]), points))
    Links.save(folder / "links", points, *(np.concatenate(part) for part in zip(*found)))
