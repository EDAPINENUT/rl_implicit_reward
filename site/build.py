"""Build the web page index.html from blog.md (needs pypandoc_binary).

    python site/build.py

The page reuses the layout of the Contrastive Generation II post: its header, cover and post card, its section
headings with icons, its collapsible boxes and its footer. Every `##` section of the post becomes one such section.
"""
import re
import tempfile
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "blog.md"
REPO = "https://github.com/EDAPINENUT/rl_implicit_reward"
SITE = "https://edapinenut.github.io/rl_implicit_reward"
AUTHOR = "Haitao Lin"
BYLINE = ('Haitao Lin @ <a href="https://hy.tencent.ai">HY</a> &amp; '
          '<a href="https://ai4s.lab.westlake.edu.cn">Talent Lab</a>')
DATE = "Dec. 2026"
HEADLINE = "RL under Implicit Reward"
DESCRIPTION = ("DPOK, Flow-GRPO, DiffusionART and FDFO as one loss indexed by a matrix of sample-dependent weights, "
               "with the sample-wise and group-wise families at its two extremes.")
ICONS = [("introduction", "fa-compass"), ("reinforce", "fa-line-chart"), ("sample-wise", "fa-dot-circle-o"),
         ("group-wise", "fa-object-group"), ("sample-dependent", "fa-th"), ("appendix", "fa-paperclip"),
         ("reference", "fa-quote-right")]


def icon(title):
    t = title.lower()
    return next((ic for key, ic in ICONS if key in t), "fa-bookmark")


def section(sid, title, content, ic):
    return (f'<div id="{sid}" class="section">\n  <h1 class="section-heading">\n'
            f'    <i class="fa {ic}" aria-hidden="true"></i>\n    {title}\n  </h1>\n'
            f'  <div class="section-content">\n{content.strip()}\n  </div>\n</div>\n')


def highlighting_css():
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write("$highlighting-css$")
    return pypandoc.convert_text("```python\nx = 1\n```", "html5", format="markdown",
                                 extra_args=["--standalone", f"--template={f.name}", "--syntax-highlighting=pygments",
                                             "--metadata", "title=x"])


# Figures are rendered at twice the width they are shown at, so that they stay sharp on a 2x screen. Those
# wider than the column are scaled down to it by the stylesheet; these are shown narrower and say so.
NARROW = {"toy_rollout": 660}


def number(src):
    """Number the figures in order of appearance and resolve `@fig:name` references, a figure being labelled by
    the file name of its image without the extension. An unknown label stops the build."""
    labels = {}

    def figure(m):
        key = Path(m.group(2)).stem
        labels[key] = n = len(labels) + 1
        size = f"{{width={NARROW[key]}px}}" if key in NARROW else ""
        return f"![**Figure {n}.** {m.group(1)}]({m.group(2)}){size}"

    src = re.sub(r"^!\[(.*?)\]\((materials/[^)\s]+)\)$", figure, src, flags=re.M)

    def ref(m):
        if m.group(1) not in labels:
            raise ValueError(f"unknown reference @fig:{m.group(1)}")
        return f"Figure {labels[m.group(1)]}"

    return re.sub(r"@fig:([\w-]+)", ref, src)


LESSONS = {"dpok": "DPOK", "flowgrpo": "Flow-GRPO", "art": "ART", "fdfo": "FDFO",
           "compare": "Sample-wise and group-wise updates"}
CHAPTERS = [(0, "Points"), (11, "Advantage"), (21, "Loss inputs"), (34, "Loss"),
            (48, "Directions"), (60, "Next step"), (70, "Dynamics")]
COMPARISON_CHAPTERS = [(0, "Four points"), (9, "Weights"), (19, "Directions"), (29, "One step"),
                       (40, "Dynamics")]


def walkthroughs(html):
    """Pandoc versions differ in whether MP4 references become an img or a video."""
    for method, title in LESSONS.items():
        stem = f"flow_{method}"
        chapters = COMPARISON_CHAPTERS if method == "compare" else CHAPTERS
        links = "".join(
            f'<button type="button" aria-controls="{stem}" data-start="{t}" '
            f'id="{stem}-{label.lower().replace(" ", "-")}">'
            f'<time datetime="PT{t}S">{t // 60}:{t % 60:02}</time>{label}</button>'
            for t, label in chapters)
        player = (
            f'<figure class="walkthrough">\n'
            f'<video id="{stem}" src="materials/{stem}.mp4" poster="materials/{stem}.jpg" '
            f'aria-label="{title} walkthrough" aria-describedby="{stem}_caption" '
            f'controls preload="metadata" playsinline>'
            f'<a href="materials/{stem}.mp4">Download the {title} video</a></video>\n'
            f'<div class="chapters" role="group" aria-label="{title} chapters" hidden>{links}</div>\n'
            f'<figcaption id="{stem}_caption">')
        pattern = (rf'<figure>\s*<(?:video|img)\s+src="materials/{stem}\.mp4"[^>]*>'
                   r'(?:.*?</video>)?\s*<figcaption[^>]*>')
        html, count = re.subn(pattern, lambda _: player, html, flags=re.S)
        if count != 1:
            raise ValueError(f"expected one {title} walkthrough, found {count}")
    return html


def collapse_subsections(content):
    """Each appendix entry becomes a box of its own, as on the reference page: the heading is the summary."""
    parts = re.split(r'(<h3\s+id="[^"]*"[^>]*>.*?</h3>)', content, flags=re.S)
    out = [parts[0].strip()]
    for i in range(1, len(parts), 2):
        title = " ".join(re.sub(r"<[^>]+>", "", parts[i]).split())
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        out.append(f"<details class=\"entry\">\n<summary>{title}</summary>\n\n{body}\n\n</details>")
    return "\n\n".join(x for x in out if x)


def collapse_all(content, summary):
    return f'<details class="entry">\n<summary>{summary}</summary>\n\n{content.strip()}\n\n</details>'


def captions(html):
    """Table and algorithm captions sit above their object, so they are styled as one block with it."""
    html = re.sub(r"<p><strong>(Table|Algorithm) (\d+)\.</strong>",
                  r'<p class="object-caption"><strong>\1 \2.</strong>', html)
    return html


def main():
    src = (ROOT / SOURCE).read_text()
    src = re.sub(r"<!--.*?-->\n?", "", src, flags=re.S)
    src = number(src)
    title_line, body = src.split("\n", 1)
    title = title_line.lstrip("#").strip()
    subtitle = title.split(": ", 1)[-1]
    html = pypandoc.convert_text(body, "html5", format="markdown",
                                 extra_args=["--mathjax", "--syntax-highlighting=pygments"])
    html = walkthroughs(html)
    html = captions(html)
    html = re.sub(r"<hr\s*/?>\n?", "", html)
    intro, *chunks = re.split(r"(?=<h2\s)", html)
    # The post opens with a drafting note rather than an overview; it becomes a note above the contents.
    note = re.sub(r"</?blockquote>\s*", "", intro).strip()
    note = f'<div class="tldr">\n{note}\n</div>\n' if note else ""
    parts, toc = [], []
    for chunk in chunks:
        m = re.match(r'<h2\s+id="([^"]+)"[^>]*>(.*?)</h2>(.*)', chunk, flags=re.S)
        sid, sec_title, content = m.groups()
        if sid == "appendix":
            content = collapse_subsections(content)
        elif sid == "references":
            content = collapse_all(content, f"{content.count('<li>')} papers, in order of first appearance")
        toc.append(f'      <li><a href="#{sid}">{sec_title}</a></li>')
        parts.append(section(sid, sec_title, content, icon(sec_title)))
    contents = note + '<ul class="contents-list">\n' + "\n".join(toc) + "\n</ul>"
    page_body = section("contents", "Contents", contents, "fa-list-ul") + "".join(parts)
    page = (ROOT / "site" / "template.html").read_text()
    for key, val in dict(headline=HEADLINE, subtitle=subtitle, description=DESCRIPTION, date=DATE, repo=REPO,
                         site=SITE, author=AUTHOR, byline=BYLINE, highlighting_css=highlighting_css(),
                         body=page_body).items():
        page = page.replace("{{" + key + "}}", val)
    (ROOT / "index.html").write_text(page)
    print(ROOT / "index.html", f"{len(page) // 1024} kB, {len(parts)} sections")


if __name__ == "__main__":
    main()
