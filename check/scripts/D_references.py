"""Read-only inventory of numbered references in the reviewed Markdown."""


failures = []


def check(name, passed, detail=""):
    print(f"{'PASS' if passed else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not passed:
        failures.append(name)


def tokens_after(text, marker):
    start = 0
    while True:
        spot = text.find(marker, start)
        if spot == -1:
            return
        start = spot + len(marker)
        yield spot, text[start:]


def numeric_references(lines, left, right, preceded_by_text=True):
    for line_no, line in enumerate(lines, start=1):
        for offset, tail in tokens_after(line, left):
            if not preceded_by_text and offset and (line[offset - 1].isalnum() or line[offset - 1] == "_"):
                continue  # Python calls such as x.mean(0) are not equations.
            if line[max(0, offset - 2):offset] == "^{" or line[max(0, offset - 1):offset] == "^":
                continue  # sample indices such as x^{(5)} or x^(5) are not equations.
            if not preceded_by_text and line[max(0, offset - 1):offset] == "}":
                continue  # arguments such as \operatorname{MSE}(0) are not equations.
            tag, delimiter, _ = tail.partition(right)
            number, qualifier, label = tag.partition(",")
            suffix_ok = not qualifier or (
                left == "[" and label.strip().startswith(("Appendix ", "Proposition "))
            )
            if delimiter and suffix_ok and number.strip().isascii() and number.strip().isdecimal():
                yield line_no, int(number.strip())


def section_label(token):
    token = token.strip(".,;:()")
    if token.replace(".", "").isdecimal():
        return token
    return None


def check_structure(lines):
    sections, chapters, appendices = set(), set(), set()
    tags, citations, bib = [], [], []
    ref_index = lines.index("## References")
    for i, line in enumerate(lines, start=1):
        if line.startswith("### "):
            heading = line.split()[1].rstrip(".")
            if heading.replace(".", "").isdecimal():
                sections.add(heading)
            elif len(heading) == 1 and heading.isascii() and heading.isupper():
                appendices.add(heading)
        if line.startswith("## ") and line.split()[1].rstrip(".").isdecimal():
            chapters.add(line.split()[1].rstrip("."))
        for _, tag in tokens_after(line, r"\tag{"):
            tags.append((i, int(tag.partition("}")[0])))
        if i > ref_index + 1 and line.partition(".")[0].isdecimal():
            bib.append(int(line.partition(".")[0]))
    prose = lines[:ref_index]
    # Citations are only searched outside fenced code blocks, where x[0] or r[1] are indices.
    prose_text, in_code = [], False
    for line in prose:
        if line.startswith("```"):
            in_code = not in_code
            prose_text.append("")
        else:
            prose_text.append("" if in_code else line)
    eq_links = tuple(numeric_references(prose, "(", ")", preceded_by_text=False))
    for line_no, citation in numeric_references(prose_text, "[", "]"):
        if citation not in dict(citations):
            citations.append((citation, line_no))
    numbering = [n for _, n in tags]
    check("Equation tags and numbered equation mentions",
          len(tags) >= 1 and numbering == list(range(1, len(tags) + 1)) and all(n in numbering for _, n in eq_links),
          f"tags={len(tags)}, mentions={len(eq_links)}")
    check("Bibliography numbered by order of first appearance",
          [n for n, _ in citations] == bib == list(range(1, 11)),
          "first citation lines=" + ",".join(str(i) for _, i in citations))

    named_links = []
    labels = {"Section": sections, "Chapter": chapters, "Appendix": appendices}
    for line_no, line in enumerate(prose, start=1):
        for kind in labels:
            for form in (kind + " ", kind + "s "):
                for _, tail in tokens_after(line, form):
                    words = tail.split()
                    if not words:
                        continue
                    if kind == "Appendix":
                        token = words[0].strip(".,;:()")
                        if len(token) == 1 and token.isascii() and token.isupper():
                            named_links.append((line_no, kind, token))
                    else:
                        first = section_label(words[0])
                        if first:
                            named_links.append((line_no, kind, first))
                        if form.endswith("s ") and len(words) >= 3 and words[1] == "and":
                            second = section_label(words[2])
                            if second:
                                named_links.append((line_no, kind, second))
    check("Section, chapter, and blog-appendix reference destinations",
          chapters == {"1", "2", "3", "4"}
          and len(appendices) >= 1 and appendices == {chr(ord("A") + k) for k in range(len(appendices))}
          and all(label in labels[kind] for _, kind, label in named_links),
          f"sections={len(sections)}, chapters={len(chapters)}, appendices={len(appendices)}")

    # A collapsible box that is never closed swallows the rest of the post, which is invisible in the source.
    depth, opened, bad = 0, [], []
    for i, line in enumerate(prose, start=1):
        if line.lstrip().startswith("<details"):
            depth += 1
            opened.append(i)
            if depth > 1:
                bad.append(i)
        if "</details>" in line:
            depth -= 1
            if opened:
                opened.pop()
    check("Collapsible boxes are closed, and never nested",
          depth == 0 and not bad and not opened,
          f"boxes={sum(l.lstrip().startswith(chr(60) + chr(100)) for l in prose)}, unclosed={opened}, nested={bad}")

    # Figures are image lines, labelled by the stem of their file and numbered by site/build.py in order of
    # appearance; the post refers to them, and titles their tips boxes, through "@fig:<stem>".
    figures, fig_links, fig_tips = {}, [], []
    for line_no, line in enumerate(prose, start=1):
        if line.startswith("!["):
            stem = line.rpartition("(")[2].rstrip(")").rpartition("/")[2].rpartition(".")[0]
            figures[stem] = (len(figures) + 1, line_no)
        for _, tail in tokens_after(line, "@fig:"):
            label = tail.partition("<")[0].strip("</b> ")
            fig_links.append((label, line_no))
            if "<summary>" in line:
                fig_tips.append((label, line_no))
    stray = [label for label, _ in fig_links if label not in figures]
    # A tips box belongs to the figure directly above it, so its summary follows that image line closely.
    adrift = [label for label, line_no in fig_tips if line_no - figures.get(label, (0, 0))[1] not in (2, 3)]
    check("Figures resolve their @fig: labels, and each tips box sits under its own figure",
          not stray and not adrift,
          f"figures={len(figures)}, references={len(fig_links)}, tips={len(fig_tips)}, "
          f"unknown={stray}, misplaced={adrift}")

    # Tables, algorithms and figures share one captioning convention: a bold caption above the
    # object, and any note about it folded into a "Tips for <kind> <n>" box below it.
    captions, caption_links, tips = {"Table": [], "Algorithm": [], "Figure": []}, [], []
    for line in prose:
        for kind in captions:
            head = line.partition(".")[0].split()
            if line.startswith(f"**{kind} ") and len(head) == 2 and head[1].isdecimal():
                captions[kind].append(int(head[1]))
            for _, tail in tokens_after(line, kind + " "):
                words = tail.split()
                if words and words[0].strip(".,;:()*").isdecimal():
                    caption_links.append((kind, int(words[0].strip(".,;:()*"))))
            for _, tail in tokens_after(line, f"<summary><b>Tips for {kind} "):
                tips.append((kind, int(tail.partition("<")[0].rstrip(". "))))
    check("Table, algorithm and figure captions numbered in order, with every mention resolved",
          all(numbers == list(range(1, len(numbers) + 1)) for numbers in captions.values())
          and all(number in captions[kind] for kind, number in caption_links + tips),
          ", ".join(f"{kind}s={len(numbers)}" for kind, numbers in captions.items())
          + f", tips={len(tips)}")

    # Numbered remarks are list items within remarks rather than numbered blocks.
    scopes = {("2.2", 2): "stochastic", ("2.3", 2): "reuse",
              ("2.3", 3): "visited states", ("2.3", 4): "implementation detail",
              ("2.4", 1): "group statistics", ("3.1", 1): "equivalence",
              ("3.1", 2): "same direction"}
    hrefs, section, in_remark = [], None, False
    item_topics = {}
    for i, line in enumerate(prose, start=1):
        if line.startswith("### "):
            section, in_remark = line.split()[1].rstrip("."), False
        elif line.startswith("**Remark") or "<summary><b>Remark" in line:
            in_remark = True
        else:
            n, _, rest = line.partition(". ")
            if in_remark and n.isdecimal():
                if (section, int(n)) in scopes:
                    item_topics[section, int(n)] = rest.lower()
            elif line.strip():
                in_remark = False
        for _, tail in tokens_after(line, "Remark "):
            number = section_label(tail.split()[0])
            if number is not None:
                prefix = line.split("Remark " + number, 1)[0]
                referred = prefix.rsplit("Section ", 1)[-1].strip(", ") if prefix.endswith(", ") and "Section " in prefix else section
                hrefs.append((i, (referred, int(number))))
    check("Numbered remark references match their intended list items",
          len(hrefs) >= 1 and all(key in scopes and scopes[key] in item_topics.get(key, "") for _, key in hrefs),
          f"mentions={len(hrefs)}")
    check("Line count (informational)", True, f"blog.md={len(lines)} lines")


if __name__ == "__main__":
    root = __file__.rsplit("/", 3)[0]
    with open(root + "/blog.md", encoding="utf-8") as file:
        check_structure(file.read().splitlines())
    raise SystemExit(bool(failures))
