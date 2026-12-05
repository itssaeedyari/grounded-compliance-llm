#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render docs/demo.gif, the quick tour at the top of the README: ask about a file, the model calls the tools, the
answer cites only IDs the tools returned, and CitationGuard removes one that no tool returned.

Usage, from the repository root, with a model server running (Quick start in the README):

    uv run --extra dev python scripts/make_demo_gif.py [--llm URL] [--model NAME] [--out PATH] [--frames DIR]
    uv run --extra dev python scripts/make_demo_gif.py --mock --out /tmp/layout.gif    # layout check, no model

Every tool call, tool result, answer and guard result comes from a real run of the tool loop at render time. --mock
swaps the model for scripted replies to check the layout, and never writes docs/demo.gif. The tour shows IDs, counts,
this project's text and the model's answer. With PCI_DSS_DATA_PATH set, it stops when the answer or a tool argument
holds an 8-word run of the licensed PCI DSS text. Needs Pillow (dev extra) and the DejaVu Sans Mono font.
"""

import argparse
import asyncio
import json
import os
import re
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from grounded_compliance.citation_guard import ID, REMOVED, check, extract_ids, redact
from grounded_compliance.mcp_tools import TOOLS
from grounded_compliance.orchestrator import http_llm, run_audit

DEFAULT_OUT = Path("docs/demo.gif")
p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--llm", default=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"))
p.add_argument("--model", default=os.environ.get("LLM_MODEL", "grounded"))
p.add_argument("--out", type=Path, default=DEFAULT_OUT)
p.add_argument("--frames", type=Path, help="Also save the last frame of each scene as PNG, for a visual check.")
p.add_argument("--mock", action="store_true", help="Scripted model replies: a layout check, never the README tour.")
a = p.parse_args()
if a.mock and a.out.resolve() == DEFAULT_OUT.resolve():
    sys.exit("--mock renders a layout check, not the README tour: pass --out with another path")

W, H, PAD, TOP, LH, SIZE, BORDER = 960, 560, 22, 96, 22, 15, 2
FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
if not Path(FONT_DIR + "DejaVuSansMono.ttf").is_file():
    sys.exit(f"DejaVu Sans Mono not found in {FONT_DIR}. Install it (e.g. fonts-dejavu) or edit FONT_DIR.")
FONT = ImageFont.truetype(FONT_DIR + "DejaVuSansMono.ttf", SIZE)
BOLD = ImageFont.truetype(FONT_DIR + "DejaVuSansMono-Bold.ttf", SIZE)
BIG = ImageFont.truetype(FONT_DIR + "DejaVuSansMono-Bold.ttf", 22)
CW = FONT.getlength("M")
COLS = int((W - 2 * PAD) / CW)
ROWS = (H - TOP - 12) // LH
IND = "      "

C = {"bg": "#0d1117", "bar": "#161b22", "line": "#30363d", "border": "#484f58", "fg": "#c9d1d9", "dim": "#8b949e",
     "white": "#f0f6fc", "green": "#3fb950", "yellow": "#d29922", "red": "#f85149", "blue": "#58a6ff",
     "purple": "#bc8cff", "cyan": "#39c5cf"}
MARK = re.compile(ID.pattern + "|" + re.escape(REMOVED))

frames: list[Image.Image] = []
durations: list[int] = []
keyframes: list[int] = []
state = {"step": "", "title": "", "lines": [], "cursor": False}


def render() -> Image.Image:
    im = Image.new("RGB", (W, H), C["bg"])
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 36], fill=C["bar"])
    for i, col in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse([16 + i * 20, 12, 28 + i * 20, 24], fill=col)
    title = "grounded-compliance · quick tour" + (" · MOCK MODEL, layout check" if a.mock else "")
    d.text(((W - FONT.getlength(title)) / 2, 9), title, font=FONT, fill=C["red" if a.mock else "dim"])
    if state["step"]:
        pill_w = BOLD.getlength(state["step"]) + 20
        d.rounded_rectangle([PAD, 50, PAD + pill_w, 78], radius=8, fill=C["blue"])
        d.text((PAD + 10, 54), state["step"], font=BOLD, fill=C["bg"])
        d.text((PAD + pill_w + 14, 54), state["title"], font=BOLD, fill=C["white"])
        d.line([PAD, 86, W - PAD, 86], fill=C["line"])
    for row, segments in enumerate(state["lines"][-ROWS:]):
        x, y = PAD, TOP + row * LH
        for text, color, bold in segments:
            d.text((x, y), text, font=BOLD if bold else FONT, fill=C[color])
            x += len(text) * CW
        if state["cursor"] and row == len(state["lines"][-ROWS:]) - 1:
            d.rectangle([x + 1, y + 2, x + CW - 1, y + LH - 4], fill=C["fg"])
    # Frame around the content area so the dark image has an edge on dark pages: top edge under the title bar.
    for box in ([0, 36, W - 1, 36 + BORDER - 1], [0, 36, BORDER - 1, H - 1], [W - BORDER, 36, W - 1, H - 1],
                [0, H - BORDER, W - 1, H - 1]):
        d.rectangle(box, fill=C["border"])
    return im


def frame(ms: int, key: bool = False) -> None:
    frames.append(render())
    durations.append(ms)
    if key:
        keyframes.append(len(frames) - 1)


def seg(text: str, color: str = "fg", bold: bool = False) -> tuple:
    return (text, color, bold)


def fit(text: str, width: int) -> str:
    return text if len(text) <= width else text[: max(width - 1, 0)] + "…"


def out(*segments, ms: int = 110) -> None:
    line = [s if isinstance(s, tuple) else seg(s) for s in segments]
    assert sum(len(s[0]) for s in line) <= COLS, f"line too long: {''.join(s[0] for s in line)}"
    state["lines"].append(line)
    frame(ms)


def typed(prefix: list[tuple], text: str, color: str = "white", step: int = 3, after: int = 350) -> None:
    assert sum(len(s[0]) for s in prefix) + len(text) <= COLS, f"line too long: {text}"
    state["lines"].append(list(prefix))
    state["cursor"] = True
    for i in range(step, len(text) + step, step):
        state["lines"][-1] = [*prefix, seg(text[:i], color)]
        frame(40)
    state["cursor"] = False
    frame(after)


def scene(step: str, title: str) -> None:
    state.update(step=step, title=title, lines=[], cursor=False)
    frame(500)


def hold(ms: int = 2000) -> None:
    frame(ms, key=True)


def marked(text: str, color: str = "fg", indent: str = IND) -> list[tuple]:
    """A line with every requirement ID in purple and every removed ID in red."""
    parts, pos = [seg(indent)], 0
    for m in MARK.finditer(text):
        hit = m.group(0)
        parts += [seg(text[pos:m.start()], color), seg(hit, "red" if hit == REMOVED else "purple", True)]
        pos = m.end()
    return [*parts, seg(text[pos:], color)]


def wrapped(text: str, limit: int) -> list[str]:
    # break_on_hyphens=False keeps IDs such as PCI-DSS-4.0.1:6.2.4 on one line
    lines = [w for para in text.replace("**", "").strip().splitlines()
             for w in (textwrap.wrap(para, COLS - len(IND), break_on_hyphens=False) or [""])]
    return lines if len(lines) <= limit else [*lines[: limit - 1], f"… {len(lines) - limit + 1} more lines"]


def id_list(ids: list[str], width: int) -> str:
    shown = ""
    for i, rid in enumerate(ids):
        nxt = (shown + " · " if shown else "") + rid
        if len(nxt) + (4 if i < len(ids) - 1 else 0) > width:
            return shown + " · …"
        shown = nxt
    return shown


# ------------------------------------------------------------------ the run: the real tool loop
QUESTION = "Does this refund handler meet ASVS 5.0.0 and PCI DSS v4.0.1?"
CODE = '''@app.route("/refund", methods=["POST"])
def refund():
    order = request.form["order_id"]
    row = db.execute("SELECT card, amount FROM orders WHERE id = " + order).fetchone()
    app.logger.info("refunding card %s", row[0])
    receipt = hashlib.md5(str(row).encode()).hexdigest()
    return jsonify(receipt=receipt)'''
FAKE = "ASVS-5.0.0:V99.9.9"


def scripted_llm():
    """--mock: call both code scanners, then answer with the first IDs they returned."""
    async def llm(messages: list[dict]) -> dict:
        if messages[-1]["role"] == "user":
            args = json.dumps({"language": "python"})
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": n, "arguments": args}}
                for n in ("scan_code_for_security_issues", "scan_code_snippet_for_pci")]}
        ids = extract_ids(" ".join(m["content"] for m in messages if m["role"] == "tool"))
        return {"role": "assistant", "content": "Scripted reply for a layout check, not model output.\n\n"
                + "\n".join(f"- Finding {i}: {rid}" for i, rid in enumerate(ids[:6], 1))}
    return llm


r = asyncio.run(run_audit(scripted_llm() if a.mock else http_llm(a.llm, a.model), QUESTION, CODE, "python"))
if not r["finished"] or not r["tool_calls"]:
    sys.exit(f"the model did not answer after calling tools; not a tour to publish: {r['tool_calls']}")
if not r["guard"]["passed"]:
    sys.exit(f"the answer cited IDs no tool returned ({r['guard']['ungrounded']}); not a tour to publish")


def eight_word_runs(text: str) -> set[str]:
    words = text.lower().split()
    return {" ".join(words[i:i + 8]) for i in range(len(words) - 7)}


def strings(x) -> list[str]:
    if isinstance(x, dict):
        return [s for v in x.values() for s in strings(v)]
    if isinstance(x, list):
        return [s for v in x for s in strings(v)]
    return [x] if isinstance(x, str) else []


if path := os.environ.get("PCI_DSS_DATA_PATH"):  # the GIF is public: no PCI SSC text in it
    licensed = set().union(*map(eight_word_runs, strings(json.loads(Path(path).read_text(encoding="utf-8")))))
    if eight_word_runs(r["raw_answer"] + " " + json.dumps([c["arguments"] for c in r["tool_calls"]])) & licensed:
        sys.exit("the answer or a tool argument repeats the licensed PCI DSS text; not a tour to publish")

results = [c["result"] for c in r["tool_calls"] if c["status"] == "ok"]
assert FAKE not in " ".join(results)
TAMPERED = f"See also {FAKE} for the logging finding."
guard = check(r["raw_answer"] + "\n" + TAMPERED, results)
assert guard["ungrounded"] == [FAKE], guard

# ------------------------------------------------------------------ scenes
scene("1/4", "Ask about a file")
out(seg("# The fine-tuned model runs behind llama.cpp, Ollama or vLLM: see Quick start in the README.", "dim"),
    ms=900)
typed([seg("$ ", "green", True)], "cat refund.py")
for line in CODE.splitlines():
    out(seg("  " + line, "cyan"), ms=70)
out("")
typed([seg("$ ", "green", True)], f'grounded-compliance ask "{QUESTION}" \\')
typed([seg("  ", "green")], "    --file refund.py --language python", after=600)
hold(2200)

scene("2/4", "The model calls the tools")
servers = sorted({t["server"] for t in TOOLS.values()})
out(seg(f"# The model sees {len(TOOLS)} tools of {len(servers)} MCP servers ({', '.join(servers)}), run in process.",
        "dim"), ms=500)
out(seg("# Scanners get the submitted file from the tool loop: the model never copies code into arguments.", "dim"),
    ms=700)
out("")
for c in r["tool_calls"]:
    ids = extract_ids(c["result"]) if c["status"] == "ok" else []
    note = f"   {c['status']} · {len(ids)} IDs"
    args = c["arguments"]
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items()) \
        if isinstance(args, dict) else json.dumps(args)
    args = fit(f"({args})", COLS - 4 - len(c["name"]) - len(note))
    out(seg("  ● ", "blue"), seg(c["name"], "blue", True), seg(args, "dim"),
        seg(note, "green" if c["status"] == "ok" else "red"), ms=300)
    if ids:
        out(seg(IND + id_list(ids, COLS - len(IND)), "purple"), ms=500)
hold(2800)

scene("3/4", "The answer cites only what the tools returned")
out(seg("Model", "cyan", True), ms=300)
for line in wrapped(r["raw_answer"], ROWS - 4):
    out(*marked(line), ms=90)
out("")
g = r["guard"]
out(seg("CitationGuard  ", "white", True), seg("✓ passed", "green", True),
    seg(f" · {len(g['cited'])} IDs cited · every one is in a tool result", "fg"), ms=300)
hold(3200)

scene("4/4", "CitationGuard removes an ID no tool returned")
out(seg("# For the demo, add a sentence with an ID that no tool returned to the end of the answer:", "dim"), ms=900)
out(*marked("+ " + TAMPERED, indent="  "), ms=900)
out("")
out(seg("CitationGuard  ", "white", True), seg("✗ 1 ungrounded ID: ", "red", True), seg(FAKE, "purple", True), ms=900)
out(*marked("→ " + redact(TAMPERED, guard["ungrounded"]), indent="  "), ms=900)
out("")
out(seg("exit status 3", "red", True), seg(" when the guard removes an ID or the model does not finish,", "fg"))
out(seg("              so a CI job fails on it", "fg"), ms=600)
hold(3400)

# end card
state.update(step="", title="", lines=[], cursor=False)
card = render()
d = ImageDraw.Draw(card)
rows = [("grounded-compliance-llm", BIG, "white"),
        ("", FONT, "fg"),
        ("A compliance assistant that cites only what its tools return", FONT, "fg"),
        ("OWASP ASVS 5.0.0 · PCI DSS v4.0.1 · privacy laws, through three MCP servers", FONT, "fg"),
        ("A laptop (GGUF), a CI runner or a GPU server (vLLM): the same audit API", FONT, "fg"),
        ("", FONT, "fg"),
        ("Advisory tool only: not legal advice or QSA compliance certification.", FONT, "dim"),
        ("Not affiliated with the OWASP Foundation or the PCI Security Standards Council.", FONT, "dim"),
        ("", FONT, "fg"),
        ("github.com/itssaeedyari/grounded-compliance-llm", BOLD, "blue")]
y = 140
for text, font, color in rows:
    d.text(((W - font.getlength(text)) / 2, y), text, font=font, fill=C[color])
    y += 40 if font is BIG else 30
frames.append(card)
durations.append(4500)
keyframes.append(len(frames) - 1)

# ------------------------------------------------------------------ encode with one shared palette
sample = Image.new("RGB", (W, H * len(keyframes)))
for i, k in enumerate(keyframes):
    sample.paste(frames[k], (0, i * H))
# MAXCOVERAGE keeps accent colors that cover few pixels (the purple IDs, red removals); median cut drops them.
palette = sample.quantize(colors=255, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
encoded = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
worst = max(max(ch.getextrema()[1] for ch in ImageChops.difference(encoded[k].convert("RGB"), frames[k]).split())
            for k in keyframes)
print(f"worst palette error on key frames: {worst}/255 per channel")
a.out.parent.mkdir(parents=True, exist_ok=True)
encoded[0].save(a.out, save_all=True, append_images=encoded[1:], duration=durations, loop=0, disposal=1)
if a.frames:
    a.frames.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(keyframes, 1):
        frames[k].save(a.frames / f"scene{i}.png")
print(f"{a.out}: {len(frames)} frames, {sum(durations) / 1000:.1f}s, {a.out.stat().st_size / 1024:.0f} KB, "
      f"{COLS} cols x {ROWS} rows")
