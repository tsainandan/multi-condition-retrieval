"""A small made-up world of books in which every right answer is known (PLAN-11.md).

Each book has six facts: a place, a kind, a period, the author's gender and two themes. Its text states each fact
plainly ("set in Peru") or quietly ("a house in Lima"), next to misleading sentences that mention facts the book
doesn't have. Searches ask for books by their facts.
"""

import re
from dataclasses import dataclass

import numpy as np

PLACES = """Peru: Lima, Cusco, Arequipa
Kenya: Nairobi, Mombasa, Kisumu
Norway: Oslo, Bergen, Tromso
Japan: Tokyo, Osaka, Kyoto
Brazil: Recife, Salvador, Manaus
Egypt: Cairo, Luxor, Aswan
Canada: Toronto, Ottawa, Calgary
India: Mumbai, Delhi, Chennai
Greece: Athens, Corfu, Patras
Poland: Warsaw, Krakow, Gdansk
Spain: Madrid, Seville, Bilbao
Italy: Rome, Naples, Turin
France: Paris, Lyon, Nantes
Germany: Berlin, Hamburg, Dresden
Turkey: Istanbul, Ankara, Izmir
Cuba: Havana, Camaguey, Holguin
Chile: Santiago, Valparaiso, Temuco
Ireland: Dublin, Cork, Galway
Iceland: Reykjavik, Akureyri, Husavik
Morocco: Fez, Rabat, Tangier
Vietnam: Hanoi, Hue, Saigon
Ghana: Accra, Kumasi, Tamale
Portugal: Lisbon, Porto, Faro
Sweden: Stockholm, Malmo, Uppsala
Austria: Vienna, Graz, Linz
Hungary: Budapest, Szeged, Pecs
Nepal: Kathmandu, Pokhara, Patan
Mexico: Puebla, Merida, Oaxaca
Finland: Helsinki, Turku, Tampere
Tunisia: Tunis, Sfax, Bizerte"""
KINDS = """crime: a detective, a stolen necklace, a killer
romance: a wedding, two lovers, a love letter
war: a soldier, a battle, a trench
horror: a haunted cellar, a monster, a curse
fantasy: a dragon, a wizard, an enchanted sword
spy: a secret agent, a coded message, a traitor
western: a cowboy, a sheriff, a saloon
adventure: a treasure map, a jungle trek, a shipwreck
comic: a prank, a clumsy waiter, a practical joke
political: an election, a minister, a coup
sports: a football final, a boxer, a marathon
robot: a spaceship, a distant planet, an android"""
PERIODS = """1860s: 1862, 1865, 1868
1880s: 1881, 1884, 1887
1890s: 1892, 1895, 1899
1900s: 1901, 1904, 1908
1910s: 1911, 1913, 1919
1920s: 1923, 1926, 1928
1930s: 1932, 1935, 1937
1950s: 1951, 1954, 1958"""
AUTHORS = "woman: she\nman: he"
THEMES = """gardening: roses, a spade, a greenhouse
chess: a checkmate, a pawn, a gambit
cooking: a recipe, a kitchen, a soup pot
music: a violin, a choir, a piano
painting: a canvas, an easel, a portrait
sailing: a mast, a rudder, an anchor
farming: a plough, a barn, a harvest
medicine: a surgeon, a hospital, a vaccine
law: a judge, a courtroom, a verdict
mining: a pickaxe, a coal shaft, a tunnel
astronomy: a telescope, a comet, an eclipse
fishing: a net, a hook, a trawler
weaving: a loom, a spindle, a tapestry
teaching: a classroom, a blackboard, a pupil
railways: a locomotive, a platform, a signal box
flying: a pilot, a propeller, an airfield
photography: a camera, a darkroom, a lens
baking: a loaf, an oven, a rolling pin
beekeeping: a hive, a honey jar, a swarm
climbing: a summit, a glacier, an ice axe
grief: a funeral, a widow, a gravestone
money: a banker, a debt, a ledger
religion: a monk, a chapel, a prayer
theatre: an actor, a stage, a curtain
journalism: a reporter, a headline, a newspaper
horses: a stable, a saddle, a bridle
wine: a vineyard, a barrel, a corkscrew
migration: a suitcase, a border guard, a passport
prison: a cell, a warden, a jailbreak
family: a grandmother, a cousin, an uncle
dance: a ballerina, a waltz, a ballroom
architecture: a blueprint, a cathedral, a scaffold
birds: a sparrow, an owl, a nest
rivers: a ferry, a waterfall, a flood
trade: a merchant, a market stall, a cargo
mathematics: a theorem, an equation, a triangle
languages: a dictionary, an interpreter, an alphabet
clocks: a pendulum, an hourglass, a dial
forests: a lumberjack, a pine grove, a clearing
pottery: a kiln, a clay bowl, a glaze"""


def _facts():
    for kind, lines in zip(
        ("place", "kind", "period", "author", "theme"), (PLACES, KINDS, PERIODS, AUTHORS, THEMES), strict=True
    ):
        for line in lines.splitlines():
            name, clues = line.split(": ")
            yield kind, name, tuple(clues.split(", "))


FACTS = tuple(_facts())
OF_KIND = {kind: [n for n, f in enumerate(FACTS) if f[0] == kind] for kind, _, _ in FACTS}
# Never used in a training search or lesson, and always stated plainly: one place, kind, period or theme in five.
HELD_OUT = frozenset(
    number
    for kind, count in {"place": 6, "kind": 2, "period": 2, "theme": 8}.items()
    for number in np.random.default_rng(11).choice(OF_KIND[kind], count, replace=False).tolist()
)

CLUE = ["The first chapter follows {}.", "The plot turns on {}.", "The cover of the book shows {}."]
CLUE_OF_ANOTHER = [
    "The author's next book follows {}.",
    "The logo of the publisher shows {}.",
    "A film of another book turns on {}.",
]
PLAIN = {
    "place": ["The story is set in {}.", "The whole story takes place in {}.", "Its plot unfolds in {}."],
    "kind": ["It is a {} novel.", "Shops sell it as a {} novel.", "It won a prize for {} novels."],
    "period": ["The story is set in the {}.", "The events happen in the {}.", "It describes life in the {}."],
    "author": ["The author is a {}.", "It was written by a {}.", "The author, a {}, lived near the coast."],
    "theme": ["The book is about {}.", "Its main subject is {}.", "Much of the book deals with {}."],
}
QUIET = {
    "place": [
        "The story opens in {}.",
        "Two families share a house in {}.",
        "The last chapter ends in the port of {}.",
    ],
    "kind": CLUE,
    "period": [
        "The story begins in {}.",
        "The first letter in it is dated {}.",
        "The events start in the spring of {}.",
    ],
    "author": [
        "{} wrote it in one winter.",
        "The author says {} rewrote it twice.",
        "{} finished it at night.",
    ],
    "theme": CLUE,
}
PLAIN_MISLEADING = {
    "place": [
        "The publisher has an office in {}.",
        "The paper for the book came from {}.",
        "The translator was born in {}.",
    ],
    "kind": [
        "Critics said it is nothing like a {} novel.",
        "The author's next book is a {} novel.",
        "Some shops put it with the {} novels by mistake.",
    ],
    "period": [
        "The book was first printed in the {}.",
        "A new edition came out in the {}.",
        "The publisher opened in the {}.",
    ],
    "author": ["The translator is a {}.", "The editor, a {}, praised it.", "The publisher was led by a {}."],
    "theme": [
        "The author's next book is about {}.",
        "The publisher also prints magazines about {}.",
        "A review compared it with a book about {}.",
    ],
}
QUIET_MISLEADING = {
    "place": PLAIN_MISLEADING["place"],
    "kind": CLUE_OF_ANOTHER,
    "period": [
        "The book was first printed in {}.",
        "A new edition came out in {}.",
        "The publisher opened in {}.",
    ],
    "author": [
        "The translator said {} liked the ending.",
        "The editor wrote that {} cried twice.",
        "The publisher said {} read it in a day.",
    ],
    "theme": CLUE_OF_ANOTHER,
}
# Sentences about this book and about another one that use exactly the same words, only in a different order.
TWISTED_TRUE = [
    "This book, unlike the publisher's next one, {}.",
    "The publisher's next book differs, as this one {}.",
]
TWISTED_FALSE = [
    "The publisher's next book, unlike this one, {}.",
    "This book differs, as the publisher's next one {}.",
]
SAYS = {
    "place": ("is set in {}", "opens in {}"),
    "kind": ("is a {} novel", "follows {}"),
    "period": ("is set in the {}", "begins in {}"),
    "author": ("was written by a {}", "was finished before {} was thirty"),
    "theme": ("is about {}", "follows {}"),
}
FILLER = [
    "The first edition had a blue cover.",
    "Copies are kept in several libraries.",
    "The audio version is nine hours long.",
    "A second edition corrected many spelling mistakes.",
    "It was sold in shops and by post.",
    "The typeface was chosen with care.",
]
FIRST = [
    "The Salt",
    "The Paper",
    "A Quiet",
    "The Long",
    "Winter",
    "The Glass",
    "Silver",
    "The Lost",
    "Another",
]
SECOND = ["Road", "House", "Garden Gate", "Season", "Letter", "Bridge", "Morning", "Shore", "Lantern", "Hour"]
WRITERS = ["Alex Morgan", "Robin Hale", "Sam Carter", "Jamie Lind", "Kim Ellis", "Chris Vance", "Noel Frost"]

ASKED = {
    "place": "set in {}",
    "kind": "that are {} novels",
    "period": "set in the {}",
    "author": "written by a {}",
    "theme": "about {}",
}
REFUSED = {
    "place": ["not set in {}", "but never set in {}", "excluding those set in {}"],
    "kind": ["that are not {} novels", "other than {} novels", "excluding {} novels"],
    "period": ["not set in the {}", "but never set in the {}", "excluding those set in the {}"],
    "author": ["not written by a {}", "but never written by a {}", "excluding those written by a {}"],
    "theme": ["not about {}", "but never about {}", "excluding those about {}"],
}
OPENING = ["books", "novels", "stories", "find books"]


def fact(name):
    return next(number for number, (_, own, _) in enumerate(FACTS) if own == name)


def tokens(text):
    return re.findall(r"[a-z0-9]+|[.,]", text.lower())


def vocabulary():
    """Every word this world can use, in a fixed order."""
    lists = [PLAIN, QUIET, PLAIN_MISLEADING, QUIET_MISLEADING, REFUSED]
    texts = [text for group in lists for options in group.values() for text in options]
    texts += [*TWISTED_TRUE, *(text for ways in SAYS.values() for text in ways)]
    texts += [*ASKED.values(), *OPENING, *FILLER, *FIRST, *SECOND, *WRITERS, "or , . by woman man she he"]
    texts += [text for _, name, clues in FACTS for text in (name, *clues)]
    return sorted({word for text in texts for word in tokens(text)})


@dataclass
class Books:
    texts: list
    has: np.ndarray  # books by facts: is it true?
    quiet: np.ndarray  # is it true, and stated quietly?
    misleading: np.ndarray  # is it false, but mentioned?


def _sentence(rng, number, quiet, misleading, twisted):
    kind, name, clues = FACTS[number]
    if quiet:
        options, value = (QUIET_MISLEADING if misleading else QUIET)[kind], clues[rng.integers(len(clues))]
    else:
        options, value = (PLAIN_MISLEADING if misleading else PLAIN)[kind], name
    text = options[rng.integers(len(options))].format(value)
    if twisted and rng.random() < twisted:
        ways = TWISTED_FALSE if misleading else TWISTED_TRUE
        text = ways[rng.integers(len(ways))].format(SAYS[kind][int(quiet)].format(value))
    text = re.sub(r"\ba (?=[aeiou])", "an ", text)
    return text[0].upper() + text[1:]


def make_books(count, seed, settings):
    """Books with their true facts. `settings`: misleading and filler sentences per book, the share of quiet facts,
    and the share of sentences that are twisted (see TWISTED_TRUE).

    Some facts go together more often than others (each place has favourite kinds and periods, each kind has favourite
    themes), because a search with "not" only makes sense if many books would fit without it. The favourites differ
    between collections, so a model can't learn them in one and use them in another.
    """
    rng = np.random.default_rng([seed, 1])
    favourite = {
        "kind": {place: rng.choice(OF_KIND["kind"], 2, replace=False) for place in OF_KIND["place"]},
        "period": {place: rng.choice(OF_KIND["period"], 2, replace=False) for place in OF_KIND["place"]},
        "theme": {kind: rng.choice(OF_KIND["theme"], 3, replace=False) for kind in OF_KIND["kind"]},
    }

    def pick(kind, given):
        if rng.random() < 0.6:
            options = favourite[kind][given]
            return int(options[0] if rng.random() < 0.6 else rng.choice(options[1:]))
        return int(rng.choice(OF_KIND[kind]))

    has, quiet, misleading = (np.zeros((count, len(FACTS)), bool) for _ in range(3))
    texts = []
    for book in range(count):
        place = int(rng.choice(OF_KIND["place"]))
        kind = pick("kind", place)
        themes = {pick("theme", kind)}
        while len(themes) < 2:
            themes.add(pick("theme", kind))
        own = [place, kind, pick("period", place), int(rng.choice(OF_KIND["author"])), *sorted(themes)]
        has[book, own] = True
        sentences = []
        for number in own:
            quiet[book, number] = number not in HELD_OUT and rng.random() < settings["quiet"]
            sentences.append(_sentence(rng, number, quiet[book, number], False, settings.get("twisted", 0)))
        for _ in range(settings["misleading"]):
            # First a kind of fact, so that every kind misleads equally often.
            options = [n for n in OF_KIND[list(OF_KIND)[rng.integers(5)]] if not has[book, n]]
            number = int(rng.choice(options))
            misleading[book, number] = True
            hint = number not in HELD_OUT and rng.random() < settings["quiet"]
            sentences.append(_sentence(rng, number, hint, True, settings.get("twisted", 0)))
        sentences += rng.choice(FILLER, settings["filler"], replace=False).tolist()
        title = f"{FIRST[rng.integers(len(FIRST))]} {SECOND[rng.integers(len(SECOND))]}"
        order = rng.permutation(len(sentences))
        texts.append(
            " ".join([f"{title} by {WRITERS[rng.integers(len(WRITERS))]}.", *(sentences[i] for i in order)])
        )
    return Books(texts, has, quiet, misleading)


@dataclass(frozen=True)
class Search:
    text: str
    type: str
    wanted: tuple
    unwanted: tuple = ()

    @property
    def key(self):
        return self.type, frozenset(self.wanted), frozenset(self.unwanted)


def right_books(search, has):
    wanted = has[:, list(search.wanted)]
    fits = wanted.any(1) if search.type == "OR" else wanted.all(1)
    return fits & ~has[:, list(search.unwanted)].any(1)


def near_miss(search, has):
    """Books that break exactly one condition. An OR has none: it counts as one condition."""
    if search.type == "OR":
        return np.zeros(len(has), bool)
    broken = (~has[:, list(search.wanted)]).sum(1) + has[:, list(search.unwanted)].sum(1)
    return broken == 1


def asked(number):
    kind, name, _ = FACTS[number]
    return ASKED[kind].format(name)


def _wording(rng, kind, wanted, unwanted):
    if kind == "OR":
        first, second = rng.permutation(wanted)
        clauses = [f"{asked(first)} or {asked(second)}"]
    else:
        clauses = [asked(number) for number in wanted]
        for number in unwanted:
            options = REFUSED[FACTS[number][0]]
            clauses.append(options[rng.integers(len(options))].format(FACTS[number][1]))
    order = rng.permutation(len(clauses))
    return f"{OPENING[rng.integers(len(OPENING))]} " + " , ".join(clauses[i] for i in order)


def make_searches(books, counts, seed, avoid=(), unseen=False, least=3, most=0.14, repeats=False):
    """Searches that `books` can answer, `counts` of each type, each about different facts than the others.

    `least` right books at least, and at most the share `most` of all. `unseen`: at least one wanted fact is held out,
    and otherwise none is. `repeats`: all but ANDs may come back in other words, because there are few
    different ones.
    """
    rng, has = np.random.default_rng([seed, 2]), books.has
    known, found = set(avoid), []
    for kind, count in counts.items():
        made = tries = 0
        while made < count:
            tries += 1
            if tries > 100 * count + 10_000:
                raise ValueError(f"only {made} of {count} {kind} searches found")
            own = np.flatnonzero(has[rng.integers(len(has))])
            unwanted = ()
            if kind == "OR":
                first = int(rng.choice(own))
                others = [n for n in OF_KIND[FACTS[first][0]] if n != first]
                if FACTS[first][0] == "author":
                    continue
                wanted = (first, int(rng.choice(others)))
            else:
                size = {"ONE": 1, "AND": int(rng.integers(2, 4)), "NOT": int(rng.integers(1, 3))}[kind]
                wanted = tuple(rng.choice(own, size, replace=False).tolist())
            if bool(set(wanted) & HELD_OUT) != unseen:
                continue
            if kind == "NOT":
                fits = has[:, list(wanted)].all(1)
                share = has[fits].mean(0)
                options = {}
                for n in np.flatnonzero((share >= 0.25) & (share <= 0.7)).tolist():
                    # "Not written by a man" only means "written by a woman", so gender is never unwanted.
                    if n not in HELD_OUT and n not in wanted and FACTS[n][0] != "author":
                        options.setdefault(FACTS[n][0], []).append(n)
                if not options:
                    continue
                group = options[list(options)[rng.integers(len(options))]]
                unwanted = (int(rng.choice(group)),)
            search = Search(_wording(rng, kind, wanted, unwanted), kind, wanted, unwanted)
            if search.key in known and not (repeats and kind != "AND" and search.key not in avoid):
                continue
            if not least <= right_books(search, has).sum() <= most * len(has):
                continue
            known.add(search.key)
            found.append(search)
            made += 1
    return found


def found_share(scores, right):
    """If N books are right, the share of them among the first N results."""
    count = int(right.sum())
    first = np.argsort(-scores, kind="stable")[:count]
    return float(right[first].mean())


def quiet_share(scores, right, quiet):
    """The same, counting only right books that are quiet about a wanted condition. Not a number if there are none."""
    first = np.argsort(-scores, kind="stable")[: int(right.sum())]
    own = right & quiet
    return float(own[first].sum() / own.sum()) if own.any() else float("nan")
