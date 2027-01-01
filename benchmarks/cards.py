"""Render the README cards from measured counts, using only the standard library."""

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

if __package__:
    from .history import REVISIONS
else:
    from history import REVISIONS

HERE = Path(__file__).resolve().parent
# Ranges are printed on every chart. Fail if a new result would be clipped.
CARDS = {
    "crossings": ("Crossing paths", "Positions within 450 units", "#67e4cb", 92, 100),
    "turns": ("Turns during gaps", "Hidden positions within 450 units", "#67e4cb", 0, 100),
    "middle": ("During overlap", "Position accuracy in the middle 3 seconds", "#ffcc89", 90, 100),
    "loss": ("Confidence during overlap", "Log loss in nats · lower is better", "#ffcc89", 0, 0.24),
    "crops": (
        "Overlapping opponents",
        "Crop scores matching separate inference",
        "#95bfff",
        0,
        100,
    ),
    "cuts": ("Replay boundaries", "Detector clips isolated from cuts", "#95bfff", 0, 100),
}


def measure(row, key):
    if key in ("middle", "loss"):
        clips = row["crossings"]
        field = "middle_loss_sum" if key == "loss" else "middle_correct"
        if key == "loss" and any(c["middle_returned"] != c["middle_eligible"] for c in clips):
            raise ValueError("Loss comparison requires all middle positions in every clip")
        if any(not math.isfinite(c[field]) or c[field] < 0 for c in clips):
            raise ValueError("Expected finite, nonnegative measurements for every clip")
        return sum(c[field] for c in clips), sum(c["middle_eligible"] for c in clips)
    samples = row[key] if key == "crossings" else [row[key]]
    return sum(x["correct"] for x in samples), sum(x["eligible"] for x in samples)


def percent(value):
    return f"{value:.2f}".rstrip("0").rstrip(".") + "%"


def card(data, key):
    title, subtitle, accent, low, high = CARDS[key]
    rows = [measure(data[sha], key) for sha in REVISIONS]
    numerator, total = rows[-1]
    is_loss = key == "loss"
    if total <= 0 or not all(
        n == total and math.isfinite(h) and h >= 0 and (is_loss or h <= n) for h, n in rows
    ):
        raise ValueError("Expected equal denominators and valid measurements")
    scale = 1 if is_loss else 100
    values = [scale * h / n for h, n in rows]
    if min(values) < low or max(values) > high:
        raise ValueError(f"Update the {key} axis range")

    def label(value):
        return f"{value:.4f}" if is_loss else percent(value)

    description = ", ".join(f"{sha[:7]} {label(value)}" for sha, value in zip(REVISIONS, values))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="420" height="302" '
        'viewBox="0 0 420 302" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(subtitle)}. {description}.</desc>',
        '<defs><linearGradient id="fill" x1="0" x2="0" y1="0" y2="1">',
        f'<stop stop-color="{accent}" stop-opacity=".18"/>',
        f'<stop offset="1" stop-color="{accent}" stop-opacity=".01"/>',
        "</linearGradient></defs>",
        '<rect x="1" y="1" width="418" height="300" rx="15" fill="#0e1d28" stroke="#2a414f"/>',
    ]

    def text(x, y, label, size, color="#f2f7fa", weight=400, align="start", mono=False):
        font = "Consolas, monospace" if mono else "Arial, Helvetica, sans-serif"
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="{font}" '
            f'font-size="{size}" font-weight="{weight}" text-anchor="{align}">'
            f"{escape(label)}</text>"
        )

    muted = "#b0c2cf"
    text(22, 34, title, 20, weight=700)
    text(22, 56, subtitle, 14, muted)
    text(20, 102, label(values[-1]), 40, weight=700)
    delta = values[-1] - values[0]
    change = f"{delta:+.4f} nats" if is_loss else f"{delta:+.2f} pp"
    text(396, 87, change, 18, accent, 700, "end")
    text(396, 105, "since first build", 13, muted, align="end")

    top, bottom = 141, 225
    for y, value in [(top, high), ((top + bottom) // 2, (low + high) / 2), (bottom, low)]:
        tick = f"{value:.2f}" if is_loss else f"{value:g}%"
        text(43, y + 4, tick, 12, muted, align="end")
        parts.append(f'<path d="M53 {y} H392" stroke="#2b4251" stroke-dasharray="3 4"/>')

    xs = [round(70 + 308 * i / (len(rows) - 1), 2) for i in range(len(rows))]
    ys = [round(bottom - (v - low) / (high - low) * (bottom - top), 2) for v in values]
    points = " ".join(f"{x},{y}" for x, y in zip(xs, ys))
    parts.append(
        f'<polygon points="{xs[0]},{bottom} {points} {xs[-1]},{bottom}" fill="url(#fill)"/>'
    )
    parts.append(
        f'<polyline points="{points}" stroke="{accent}" stroke-width="2.5" '
        'fill="none" stroke-linejoin="round"/>'
    )
    for i, (x, y) in enumerate(zip(xs, ys)):
        last = i == len(xs) - 1
        color = accent if last else "#e1ebf0"
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="4.5" fill="{accent if last else "#0e1d28"}" '
            f'stroke="{accent}" stroke-width="2"/>'
        )
        text(x, y - 11, label(values[i]), 12, color, 700, "middle")
        text(x, 247, REVISIONS[i][:7], 12, color if last else muted, 400, "middle", True)

    parts.append('<path d="M22 263 H398" stroke="#2b4251"/>')
    text(22, 286, "Every build" if is_loss else "Latest build", 14, muted)
    sample = f"{total:,} positions" if is_loss else f"{numerator:,} / {total:,}"
    text(397, 286, sample, 15, weight=700, align="end")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8-sig"))
    if set(data) != set(REVISIONS) or len({row["checkpoint"] for row in data.values()}) != 1:
        raise ValueError("Expected one checkpoint and all pinned revisions")
    for key in CARDS:
        (HERE / f"{key}.svg").write_text(card(data, key), encoding="utf-8")


if __name__ == "__main__":
    main()
