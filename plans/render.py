"""Build the GitHub reading editions from the two interactive HTML plans.

After editing a checklist, run python -m pip install beautifulsoup4 and
python plans/render.py. The checklists themselves need only a browser.
"""

from html import escape
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
FOUNDATIONS = "4-week-dl-plan"
POST_TRAINING = "weeks-5-12-post-training-track"


def day(card):
    heading = card.h3
    number = heading.select_one(".daynum").get_text(strip=True)
    title = heading.select_one(".dtitle").get_text(strip=True)
    time = heading.select_one(".dtotal").get_text(strip=True)
    parts = [f"<strong>{escape(number)}</strong>", escape(title), escape(time)]
    badge = heading.select_one(".badge")
    if badge:
        parts.append(escape(badge.get_text(strip=True)))

    lines = ["<details>", "<summary>" + " · ".join(parts) + "</summary>", "", "<ul>"]
    for task in card.select("label"):
        block = task.select_one(".blk").get_text(strip=True)
        duration = task.select_one(".time").get_text(strip=True)
        body = task.select_one(".txt").decode_contents().strip()
        label = escape(f"{block} · {duration}")
        lines.append(f"<li><strong>{label}</strong> — {body}</li>")
    return "\n".join([*lines, "</ul>", "", "</details>"])


def reference_material(section):
    """Keep setup code, study guidance, drill lists and the GPU budget."""
    for item in section.find_all(recursive=False):
        if item.name == "h2":
            yield "### " + item.find(string=True, recursive=False).strip()
        elif item.name == "pre":
            yield "```text\n" + item.get_text().strip() + "\n```"
        elif item.find("svg"):
            # Provide a text equivalent of the coding practice diagram.
            labels = [t.get_text(strip=True) for t in item.select("svg text")]
            yield "\n".join(f"- **{a}** — {b}" for a, b in zip(labels[1::2], labels[2::2]))
        elif item.find("table"):
            yield str(item.table)
        elif item.name == "p" and item.get_text(strip=True).startswith("One evening of setup so that"):
            continue  # The previous paragraph already introduces the same checklist.
        elif item.name == "p":
            yield item.decode_contents().strip()
        elif item.name != "hr":
            yield str(item)


def render(name):
    source = ROOT / f"{name}.html"
    doc = BeautifulSoup(source.read_text(encoding="utf-8"), "html.parser")
    first = name == FOUNDATIONS
    title = "Weeks 1–4 · Deep learning foundations" if first else "Weeks 5–12 · Post-training"
    sections = []
    for panel in doc.select(".panel[data-panel]"):
        tab = panel["data-panel"]
        if tab.startswith("w"):
            heading = f"Week {tab[1:]}"
            topic = panel.h2.find(string=True, recursive=False).strip()
            blocks = [f"**{topic}**"]
            if panel.select_one(".wdesc"):
                blocks.append(panel.select_one(".wdesc").decode_contents().strip())
            blocks.extend(day(card) for card in panel.select("section.card"))
        else:
            heading = {"setup": "Setup", "leetcode": "Coding practice", "rules": "Study notes"}[tab]
            blocks = list(reference_material(panel.select_one(".doc")))
            if tab == "setup" and first:
                blocks.insert(0, "If you cloned this repository, the folders and tutor instructions "
                                 "already exist. You can skip creating them and start with the environment.")
        sections.append((heading, blocks))

    links = " · ".join(f"[{h}](#{h.lower().replace(' ', '-')})" for h, _ in sections)
    other = (f"[Continue to post-training]({POST_TRAINING}.md)" if first else
             f"[Review the foundations]({FOUNDATIONS}.md)")
    nav = f"[Curriculum](../README.md) · [HTML checklist]({source.name}) · {other}"
    intro = ("Expand a day to see the exercises. To track progress, download the HTML checklist "
             "and open it in your browser.")
    out = [f"# {title}", nav, intro, links]
    for heading, blocks in sections:
        out.extend([f"## {heading}", *blocks])
    out.append(nav)
    markdown = "\n\n".join(out)
    if markdown.count("<li><strong>") < len(doc.select("input[data-task]")):
        raise ValueError(f"Missing exercises in {name}")
    cleaned = "\n".join(line.rstrip() for line in markdown.splitlines())
    source.with_suffix(".md").write_bytes((cleaned + "\n").encode("utf-8"))


if __name__ == "__main__":
    for plan in (FOUNDATIONS, POST_TRAINING):
        render(plan)
