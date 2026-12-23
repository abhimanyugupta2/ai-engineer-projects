"""Step 1: turn handbook pages (Markdown) into short passages that remember where they came from."""
import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 1200   # about 250 words: long enough to hold a rule, short enough to be specific
MIN_CHARS = 40     # skip leftovers such as a lone link
SITE = "https://handbook.gitlab.com/handbook/"


@dataclass(frozen=True)
class Passage:
    page: str      # e.g. finance/expenses.md
    title: str     # page title
    heading: str   # section path, e.g. "Travel > Meals"
    url: str       # public link, jumping to the section
    text: str

    @property
    def searchable(self) -> str:
        """Text used for searching: a passage saying "up to 25 days" needs its headings to be found."""
        return f"{self.title}. {self.heading}\n{self.text}"


def clean(md: str) -> str:
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    md = re.sub(r"\{\{[<%].*?[%>]\}\}", "", md, flags=re.S)          # website-only shortcodes
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)                     # images
    md = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", md)                 # links: keep the words
    md = re.sub(r"</?[a-zA-Z][^>]*>", "", md)                        # HTML tags
    return re.sub(r"\n{3,}", "\n\n", md)


def slug(heading: str) -> str:
    heading = re.sub(r"[^\w\s-]", "", heading.lower())
    return re.sub(r"\s", "-", heading.strip())


def split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Pack whole lines together up to the limit; cut a single huge line at sentence ends."""
    pieces: list[str] = []
    for line in text.split("\n"):
        if len(line) <= limit:
            pieces.append(line)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            while len(sentence) > limit:
                pieces.append(sentence[:limit])
                sentence = sentence[limit:]
            if current and len(current) + len(sentence) + 1 > limit:
                pieces.append(current)
                current = ""
            current = f"{current} {sentence}".strip()
        pieces.append(current)
    out, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > limit:
            out.append(current)
            current = ""
        current = f"{current}\n{piece}" if current else piece
    return [p.strip() for p in [*out, current] if p.strip()]


def split_page(page: str, raw: str) -> list[Passage]:
    title, body = Path(page).stem, raw
    front = re.match(r"---\n(.*?)\n---\n?", raw, flags=re.S)
    if front:
        body = raw[front.end():]
        found = re.search(r"^title:\s*(.+)$", front[1], flags=re.M)
        if found:
            title = found[1].strip().strip("\"'")
    base = SITE + re.sub(r"(_index)?\.md$", "", page).strip("/") + "/"

    passages: list[Passage] = []
    path: list[tuple[int, str]] = []
    lines: list[str] = []

    def flush() -> None:
        heading = " > ".join(h for _, h in path)
        url = base + (f"#{slug(path[-1][1])}" if path else "")
        for text in split_long("\n".join(lines).strip()):
            if len(text) >= MIN_CHARS:
                passages.append(Passage(page, title, heading, url, text))
        lines.clear()

    in_code = False
    for line in clean(body).split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"(#{1,6})\s+(.+?)\s*(\{#.*\})?\s*#*$", line)
        if not heading:
            lines.append(line)
            continue
        flush()
        level = len(heading[1])
        path[:] = [(n, h) for n, h in path if n < level]
        path.append((level, heading[2].strip("* ")))
    flush()
    return passages


def load_passages(folder: Path) -> list[Passage]:
    out: list[Passage] = []
    for file in sorted(folder.rglob("*.md")):
        out += split_page(file.relative_to(folder).as_posix(), file.read_text(encoding="utf-8"))
    return out
