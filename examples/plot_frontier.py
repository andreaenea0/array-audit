"""Draw the README comparison from the same knots and decisions as the report."""

import argparse
import json
from pathlib import Path

from array_audit import recheck
from array_audit_frontier import checked_points
from array_audit_view import chart


def draw(receipt):
    points = checked_points(receipt)
    a = receipt["atol"]
    ratios = (receipt["rtol"], 1e-6)
    plot, xs, ys = chart(points, a, ratios[0])
    body = plot.split("\n", 1)[1].split('<g id="marker">')[0]
    pairs = receipt["statistics"]["elements"]
    height = 282 - 240 * a / ys
    shape = " × ".join(str(n) for n in receipt["reference"]["shape"])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="408" viewBox="0 0 1160 408">',
        "<title>Two policies evaluated on one tolerance frontier</title>",
        '<rect width="1160" height="408" rx="14" fill="#f3f7fa"/>',
        '<path d="M715 0H1146Q1160 0 1160 14V394Q1160 408 1146 408H715Z" fill="#102c42"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
        '<g transform="translate(12 30)">',
        body,
        f'<path d="M96 {height:g} H656" stroke="#264257" stroke-width="1.7" stroke-dasharray="5 6"/>',
        '<text x="519" y="95" font-size="18" font-weight="bold" fill="#09655b">PASS</text>',
        '<text x="175" y="244" font-size="18" font-weight="bold" fill="#a83315">FAIL</text>',
        "</g>",
    ]
    info = []
    for i, r in enumerate(ratios):
        x = 96 + 560 * r / xs
        result = recheck(receipt, atol=a, rtol=r)
        good = result["passed"]
        label = "PASS" if good else "FAIL"
        color = "#086b62" if good else "#b53710"
        light = "#8ee8cd" if good else "#ffb292"
        mark = chr(ord("A") + i)
        y = 200 + 96 * i
        svg.extend(
            [
                f'<circle cx="{x:g}" cy="{height:g}" r="15" fill="{color}" stroke="white" stroke-width="2.5"/>',
                f'<text x="{x:g}" y="{height + 5:g}" text-anchor="middle" fill="white" font-size="15" font-weight="bold">{mark}</text>',
            ]
        )
        binding = result["binding_witness"]
        coord = "—" if binding is None else str(binding["coordinate"])
        info.extend(
            [
                f'<circle cx="759" cy="{y}" r="14" fill="{light}"/>',
                f'<text x="759" y="{y + 5}" font-size="15" text-anchor="middle" fill="#102c42" font-weight="bold">{mark}</text>',
                f'<text x="788" y="{y + 6}" font-size="19" fill="white">rtol = {r:g}</text>',
                f'<text x="1124" y="{y + 6}" font-size="19" text-anchor="end" fill="{light}" font-weight="bold">{label}</text>',
                f'<text x="788" y="{y + 39}" font-size="17" fill="#c1d9e8">Limiting cell  {coord}</text>',
            ]
        )
    svg.extend(
        [
            "</g>",
            f'<text x="745" y="43" fill="#a5c4d5" letter-spacing="1.3" font-size="15" font-weight="bold">HEAT EQUATION   /   {shape}</text>',
            f'<text x="745" y="92" fill="white" font-weight="bold" font-size="32">{pairs:,} pairs</text>',
            f'<text x="745" y="132" fill="#8ee8cd" font-weight="bold" font-size="32">{len(points)} boundary cells</text>',
            '<path d="M745 159H1127 M745 259H1127" stroke="#365268"/>',
            *info,
            f'<text x="745" y="382" fill="#c1d9e8" font-size="17">Both queries use atol = {a:g}</text>',
            "</g></svg>",
            "",
        ]
    )
    return "\n".join(svg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs/frontier.svg"))
    args = parser.parse_args()
    args.out.write_text(draw(json.loads(args.receipt.read_bytes())), encoding="utf-8")
