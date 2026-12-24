"""Facts for the page: real test messages, and what happens when unsure messages go to a person.   python -m train.extras

The limit is chosen on the validation messages: the lowest step at which at least 95% of the messages sorted by the AI are right.
The numbers shown on the page come from the test messages. Takes about 3 minutes.
"""
import json
import random
from pathlib import Path

from app.main import Classifier

from .data import load, save_result

STEPS = range(0, 100, 5)


def curve(answers: list[tuple[bool, float]]) -> list[dict]:
    """For each limit: the share of messages the AI sorts by itself, and how many of those are right."""
    out = []
    for at in STEPS:
        sure = [right for right, confidence in answers if confidence >= at / 100]
        out.append({"at": at, "sorted": round(len(sure) / len(answers), 4), "right": round(sum(sure) / max(len(sure), 1), 4)})
    return out


def main() -> None:
    _, val, test, names = load()
    classify = Classifier()

    def answers(rows):
        top = [classify(text)[0] for text, _ in rows]
        return [(t["topic"] == names[label], t["confidence"]) for t, (_, label) in zip(top, rows)]

    limit = next(s["at"] for s in curve(answers(val)) if s["right"] >= 0.95)
    result = curve(answers(test))
    # One message per topic, drawn at random and not by how well the AI does on them.
    pick = random.Random(77)
    messages = [{"text": pick.choice([t for t, l in test if l == i and len(t) <= 160]), "topic": name} for i, name in enumerate(names)]
    file = Path(__file__).parent.parent / "app" / "extras.json"
    file.write_text(json.dumps({"limit": limit, "how_sure": result, "messages": messages}, indent=1, ensure_ascii=False) + "\n")
    save_result("Unsure messages go to a person", {"limit": limit, **next(s for s in result if s["at"] == limit)})


if __name__ == "__main__":
    main()
