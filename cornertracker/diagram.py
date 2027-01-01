"""Step 2: draw the top-down diagram and the one-page report."""
from __future__ import annotations

from html import escape

from .pitch import LINES
from .routines import ZONES, group, tendencies, typical, zone

ATT, DEF, OTHER, BALL = "#d9530f", "#1f4fd8", "#66727f", "#101b2d"
S, W, D = 10, 60, 27  # pixels per metre, metres across, metres deep


def _p(x, y):
    return (y + W / 2) * S, (x + 3) * S


def svg(corner) -> str:
    """Goal at the top, attackers in orange with an arrow for each run."""
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W*S} {(D+3)*S}" '
         'font-family="system-ui, sans-serif" role="img" aria-label="Corner diagram">',
         '<defs>']
    for n, c in (("a", ATT), ("d", DEF), ("b", BALL), ("o", OTHER)):
        o.append(f'<marker id="{n}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" '
                 f'markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8z" fill="{c}"/></marker>')
    o.append(f'</defs><rect width="{W*S}" height="{(D+3)*S}" fill="#f7f9fb"/>')
    for line in LINES:
        pts = " ".join("%.1f,%.1f" % _p(*q) for q in line)
        o.append(f'<polyline points="{pts}" fill="none" stroke="#a3aebc" stroke-width="2"/>')
    (gx, gy), (hx, _) = _p(0, -3.66), _p(0, 3.66)
    o.append(f'<rect x="{gx:.1f}" y="{gy-20:.1f}" width="{hx-gx:.1f}" height="20" fill="none" '
             'stroke="#536074" stroke-width="3"/>')
    sx, sy = _p(11, 0)
    o.append(f'<circle cx="{sx}" cy="{sy}" r="2.5" fill="#a3aebc"/>')
    dl = corner.get("delivery")
    if dl:
        x0 = 3 if corner["side"] == "L" else W * S - 3
        x1, y1 = _p(dl["x"], dl["y"])
        o.append(f'<path d="M{x0} {_p(0,0)[1]}L{x1:.1f} {y1:.1f}" stroke="{BALL}" fill="none" '
                 'stroke-width="2" stroke-dasharray="7 5" marker-end="url(#b)"/>')
    for p in corner["players"]:
        att = p["team"] == corner["attacking"]
        k, c = ("o", OTHER) if p["team"] == "other" else ("a", ATT) if att else ("d", DEF)
        x, y = _p(p["x"], p["y"])
        if p.get("end"):
            ex, ey = _p(p["end"]["x"], p["end"]["y"])
            if abs(ex - x) + abs(ey - y) > 8:
                via = "".join("L%.1f %.1f" % _p(*q[1:]) for q in p.get("path") or []
                              # near the tip, the arrow needs one clean segment to point along
                              if abs(q[1] - p["end"]["x"]) + abs(q[2] - p["end"]["y"]) > .7)
                o.append(f'<path d="M{x:.1f} {y:.1f}{via}L{ex:.1f} {ey:.1f}" stroke="{c}" fill="none" '
                         f'stroke-width="2.5" marker-end="url(#{k})"/>')
        o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{c}" stroke="#fff" stroke-width="1.5"/>')
        if p.get("label"):
            o.append(f'<text x="{x:.1f}" y="{y+18:.1f}" font-size="11" text-anchor="middle" '
                     f'fill="#101b2d">{escape(str(p["label"])[:12])}</text>')
    return "".join(o) + "</svg>"


def report(corners, team="", note="", source="") -> str:
    """A printable page. Open it in a browser and print to PDF."""
    t = tendencies(corners)
    side = []
    for k, name in (("L", "left"), ("R", "right")):
        s = t[k]
        if s["seen"]:
            z = ", ".join(f"{a.lower()} {n}" for a, n in s["zones"].items()) or "delivery not marked"
            extra = ", ".join(f"{a} {n}" for d in ("swing", "outcome") for a, n in s[d].items())
            side.append(f"<p><b>From the {name} ({s['seen']} seen):</b> {escape(z)}"
                        + (f". {escape(extra)}" if extra else "") + "</p>")
    # Counts and patterns below include guesses nobody has confirmed, so say how many.
    k = sum(bool(c.get("unsure")) for c in corners)
    if k:
        side.append(f'<p class="check">{k} of {len(corners)} still {"has" if k == 1 else "have"} things to check, so this may change.</p>')
    cards = []
    for i, g in enumerate(group(corners)[:4], 1):
        c = typical(corners, g)
        zs = f", {ZONES[zone((c['delivery']['x'], c['delivery']['y']), c['side'])].lower()}" if c.get("delivery") else ""
        n = f"seen {len(g)} times" if len(g) > 1 else "seen once"
        cards.append(f"<figure>{svg(c)}<figcaption><b>Pattern {i}</b>, {n}{zs}"
                     + (f"<br>{escape(c['notes'])}" if c.get("notes") else "") + "</figcaption></figure>")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,"><title>{escape(team)} corners</title><style>
@font-face{{font-family:Barlow;font-weight:400;src:url(/static/fonts/barlow-latin-400-normal.woff2) format("woff2")}}
@font-face{{font-family:Barlow;font-weight:600;src:url(/static/fonts/barlow-latin-600-normal.woff2) format("woff2")}}
@font-face{{font-family:"Barlow Condensed";font-weight:600;src:url(/static/fonts/barlow-condensed-latin-600-normal.woff2) format("woff2")}}
body{{font:15px/1.5 Barlow,system-ui,sans-serif;color:#101b2d;max-width:860px;margin:32px auto;padding:0 16px}}
b{{font-weight:600}}h1{{font:600 34px/1.1 "Barlow Condensed",Barlow,system-ui,sans-serif;margin:0}}
.src{{color:#536074;margin:4px 0 16px;padding-bottom:14px;border-bottom:3px solid #101b2d}}
.check{{background:#fff3d1;color:#7a4b00;padding:8px 12px}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px;margin-top:20px}}
figure{{margin:0;break-inside:avoid}}svg{{width:100%;display:block;border:1px solid #dce1e8;-webkit-print-color-adjust:exact;print-color-adjust:exact}}
figcaption{{margin-top:8px}}.key{{margin-top:16px}}.key span{{margin-right:14px}}.note{{border-top:1px solid #dce1e8;margin-top:16px;padding-top:12px}}
@media print{{body{{margin:0;max-width:none}}}}</style>
<h1>{escape(team) or 'Team'}: attacking corners</h1>
<p class="src">Based on {len(corners)} corner{'s' if len(corners) != 1 else ''}{': ' + escape(source) if source else ''}</p>
{''.join(side)}<div class="g">{''.join(cards)}</div>
<p class="key"><span style="color:{ATT}">● attackers</span><span style="color:{DEF}">● defenders</span>
<span style="color:{OTHER}">● keeper, referee</span><span>dashed line: delivery</span></p>
{f'<p class="note"><b>Suggestion:</b> {escape(note)}</p>' if note else ''}</html>"""
