"""Render eval/last_run.json as a terminal-style PNG "screenshot".

Usage:
    python -m assignment_group_evaluation_agent.eval.render_results [out.png] [model]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_EVAL_DIR = Path(__file__).resolve().parent

# Terminal palette
BG = (13, 17, 23)
FG = (201, 209, 217)
GREEN = (63, 185, 80)
RED = (248, 81, 73)
YELLOW = (210, 153, 34)
CYAN = (57, 197, 207)
DIM = (110, 118, 129)

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/Library/Fonts/Courier New.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _build_lines(results: list[dict], model: str) -> list[tuple[str, tuple]]:
    lines: list[tuple[str, tuple]] = []
    lines.append(("$ python -m assignment_group_evaluation_agent.eval.run_eval --runs 3", DIM))
    lines.append((f"  model={model}", DIM))
    lines.append(("", FG))
    passes = sum(1 for r in results if r["group_pass"])
    for r in results:
        ok = r["group_pass"]
        tag = "PASS" if ok else "FAIL"
        consist = "stable" if r.get("group_consistent") and r.get("action_consistent") else "VARIED"
        head_color = GREEN if ok else RED
        lines.append((f"[{tag}] {r['case_id']}   ({consist}, {len(r['attempts'])} runs)", head_color))
        lines.append((f"   expected : {r['expected_group']}  |  {r['expected_action']}", DIM))
        lines.append((f"   majority : {r['majority_group']}  |  {r['majority_action']}",
                      GREEN if ok else YELLOW))
        for i, a in enumerate(r["attempts"], 1):
            txt = (f"     run {i}: group={a['assigned_group']!r}  action={a['action']!r}  "
                   f"priority={a['priority']!r}  conf={a['confidence']!r}")
            lines.append((txt, FG if a.get("assigned_group") else RED))
        lines.append(("", FG))
    varied = [r["case_id"] for r in results
              if not (r.get("group_consistent") and r.get("action_consistent"))]
    lines.append(("-" * 64, DIM))
    lines.append((f"Group accuracy (majority vote): {passes}/{len(results)}", CYAN))
    lines.append((f"Run-to-run inconsistency: {varied or 'none'}",
                  RED if varied else CYAN))
    return lines


def render(results: list[dict], model: str, out_path: Path) -> Path:
    font = _font(20)
    line_h = 28
    pad = 24
    width = 1180
    height = pad * 2 + line_h * (len(_build_lines(results, model)) + 1)

    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)

    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([pad + i * 22, pad // 2, pad + i * 22 + 12, pad // 2 + 12], fill=c)

    y = pad + 18
    for text, color in _build_lines(results, model):
        draw.text((pad, y), text, font=font, fill=color)
        y += line_h

    img.save(out_path)
    return out_path


def main() -> None:
    results = json.loads((_EVAL_DIR / "last_run.json").read_text(encoding="utf-8"))
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else _EVAL_DIR / "results.png"
    model = sys.argv[2] if len(sys.argv) > 2 else "gemini-3.1-flash-lite"
    render(results, model, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
