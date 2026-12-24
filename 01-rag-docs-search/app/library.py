"""The handbook as a library for the web page: each handbook page is a book, each passage one page of that book."""
from .ingest import Passage
from .search import SearchEngine, ranked

# First match wins. Only names the shelves on the web page; the search does not use it.
P, F = "people-group/", "finance/"
SECTIONS = [
    ("Time off", P + "time-off"),
    ("Travel and expenses", F + "expenses", F + "travel", F + "spending"),
    ("Joining and leaving", P + "general-onboarding", P + "offboarding", P + "contracts", P + "relocation", P + "visas"),
    ("Reviews and promotion", P + "360", P + "competencies", P + "guidance", P + "promotion", P + "quarterly", P + "talent"),
    ("Learning", P + "learning", F + "growth"),
    ("Conduct and respect", P + "acceptable", P + "anti", P + "orientation", P + "pronouns", P + "team-member",
     P + "people-compliance"),
    ("People data", P + "people-ops-tech"),
    ("People team", P),
    ("Buying and suppliers", F + "procurement"),
    ("JiHu (China)", F + "jihu"),
    ("Accounts and planning", F),
]


def section(page: str) -> str:
    for name, *starts in SECTIONS:
        if page.startswith(tuple(starts)):
            return name
    return page.split("/")[0].replace("-", " ").capitalize()


class Library:
    def __init__(self, engine: SearchEngine):
        self.engine = engine
        self.books: list[list[Passage]] = []
        self.place: list[tuple[int, int]] = []             # for every passage: its book, and its page in that book
        for p in engine.passages:
            if not self.books or self.books[-1][0].page != p.page:
                self.books.append([])
            self.books[-1].append(p)
            self.place.append((len(self.books) - 1, len(self.books[-1]) - 1))

    def find(self, passage: Passage) -> dict:
        book, page = self.place[self.engine.position[passage]]
        return {"book": book, "page": page}

    def shelf(self) -> list[dict]:
        return [{"id": i, "title": b[0].title, "section": section(b[0].page), "passages": len(b)}
                for i, b in enumerate(self.books)]

    def read(self, book: int) -> dict:
        """One whole book. `book` is a place in a list made at start, so it can never point to another file."""
        pages = self.books[book]
        return {"id": book, "title": pages[0].title, "section": section(pages[0].page), "url": pages[0].url.split("#")[0],
                "pages": [{"heading": p.heading, "anchor": p.url.partition("#")[2], "text": p.text} for p in pages]}

    def same_words(self, question: str, k: int = 8) -> list[int]:
        """The books that share most words with the question. Keyword search only, so it takes under a millisecond."""
        scores = self.engine.bm25.scores(question)
        return list(dict.fromkeys(self.place[i][0] for i in ranked(scores, only_positive=True)))[:k]
