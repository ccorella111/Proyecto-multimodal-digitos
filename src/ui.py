"""Componentes visuales de la app: íconos Lucide y estilos.

Los íconos provienen del paquete lucide-static (licencia ISC,
https://lucide.dev). Se guardan en assets/icons/ para que la demostración
funcione sin internet; si falta alguno, se descarga de la CDN de jsDelivr.
"""
from __future__ import annotations

import html
import re
import urllib.request
from functools import lru_cache

from src.common import ROOT

ICON_DIR = ROOT / "assets" / "icons"
LUCIDE_CDN = "https://cdn.jsdelivr.net/npm/lucide-static@1.77.0/icons/{}.svg"

ACCENT = "#2f5d8a"
MUTED = "#6b6b70"
OK = "#2e7d4f"
BAD = "#b3261e"


@lru_cache(maxsize=None)
def _svg_source(name: str) -> str:
    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        try:
            with urllib.request.urlopen(LUCIDE_CDN.format(name), timeout=5) as r:
                path.write_bytes(r.read())
        except OSError:
            return ""
    svg = path.read_text(encoding="utf-8")
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    return re.sub(r"\s+", " ", svg).strip()


def icon(name: str, size: int = 16, color: str = "currentColor", stroke: float = 1.75) -> str:
    svg = _svg_source(name)
    if not svg:
        return ""
    svg = re.sub(r'width="\d+"', f'width="{size}"', svg, count=1)
    svg = re.sub(r'height="\d+"', f'height="{size}"', svg, count=1)
    svg = svg.replace('stroke="currentColor"', f'stroke="{color}"')
    svg = re.sub(r'stroke-width="[\d.]+"', f'stroke-width="{stroke}"', svg, count=1)
    return svg.replace("<svg", '<svg style="vertical-align:-0.18em;flex-shrink:0"', 1)


CSS = f"""
<style>
/* Oculta menú, botón Deploy y decoraciones, pero NO la cabecera: ahí vive el botón
   para volver a mostrar la barra lateral. */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {{
  display: flex !important; visibility: visible !important; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}

/* Pestañas: subrayado simple */
.stTabs [data-baseweb="tab-list"] {{ gap: 1.75rem; border-bottom: 1px solid #e2e2dd; }}
.stTabs [data-baseweb="tab"] {{ padding: 0.5rem 0; font-weight: 500; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: #1c1c1e; }}

/* Barra lateral */
section[data-testid="stSidebar"] {{ border-right: 1px solid #e2e2dd; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}

.app-header {{ display:flex; justify-content:space-between; align-items:flex-end;
  border-bottom:1px solid #e2e2dd; padding-bottom:0.9rem; margin-bottom:0.4rem; }}
.app-header h1 {{ font-size:1.45rem; font-weight:600; margin:0; padding:0; }}
.app-header .sub {{ color:{MUTED}; font-size:0.9rem; margin-top:0.2rem; }}
.app-header .meta {{ color:{MUTED}; font-size:0.78rem; text-align:right;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; line-height:1.5; }}

.sec {{ display:flex; align-items:center; gap:0.5rem; font-weight:600;
  font-size:0.95rem; margin:0.6rem 0 0.5rem; color:#1c1c1e; }}
.side-sec {{ display:flex; align-items:center; gap:0.45rem; font-size:0.72rem;
  text-transform:uppercase; letter-spacing:0.07em; color:{MUTED}; font-weight:600;
  margin:0.4rem 0 0.2rem; }}
.note {{ color:{MUTED}; font-size:0.85rem; line-height:1.45; }}

.stats {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr));
  gap:0.6rem; margin:0.3rem 0 0.8rem; }}
.stat {{ border:1px solid #e2e2dd; border-radius:6px; padding:0.65rem 0.8rem;
  background:#fff; }}
.stat .lbl {{ font-size:0.72rem; color:{MUTED}; text-transform:uppercase;
  letter-spacing:0.06em; display:flex; gap:0.35rem; align-items:center; }}
.stat .val {{ font-size:1.45rem; font-weight:600; margin-top:0.15rem;
  font-variant-numeric: tabular-nums; }}
.stat .hint {{ font-size:0.78rem; color:{MUTED}; margin-top:0.1rem; }}

.badge {{ display:inline-flex; align-items:center; gap:0.35rem; font-size:0.8rem;
  padding:0.18rem 0.55rem; border-radius:4px; font-weight:500; }}
.badge.ok {{ color:{OK}; background:#e9f3ec; }}
.badge.bad {{ color:{BAD}; background:#f8e9e7; }}

.prediction {{ border:1px solid #e2e2dd; border-radius:6px; background:#fff;
  padding:0.9rem 1rem; display:flex; align-items:baseline; gap:1rem; }}
.prediction .digit {{ font-size:3rem; font-weight:600; line-height:1;
  font-variant-numeric: tabular-nums; color:{ACCENT}; }}
.prediction .txt {{ color:{MUTED}; font-size:0.9rem; }}

.bars {{ margin-top:0.6rem; }}
.bar-row {{ display:grid; grid-template-columns:1.4rem 1fr 3.2rem; gap:0.6rem;
  align-items:center; font-size:0.82rem; margin:0.18rem 0;
  font-variant-numeric: tabular-nums; }}
.bar-row .track {{ background:#ecece8; height:8px; border-radius:2px; overflow:hidden; }}
.bar-row .fill {{ background:#b9c6d3; height:100%; }}
.bar-row.top .fill {{ background:{ACCENT}; }}
.bar-row.top {{ font-weight:600; }}
.bar-row .pct {{ text-align:right; color:{MUTED}; }}

.transcript {{ border:1px solid #e2e2dd; border-radius:6px; background:#fff;
  padding:0.9rem 1rem; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size:1.05rem; }}
.transcript .digits {{ font-size:1.9rem; font-weight:600; color:{ACCENT};
  letter-spacing:0.12em; margin-top:0.3rem; }}
.empty {{ border:1px dashed #d6d6d0; border-radius:6px; padding:2.2rem 1rem;
  text-align:center; color:{MUTED}; font-size:0.88rem; }}
</style>
"""


def esc(x) -> str:
    return html.escape(str(x))


def section(title: str, icon_name: str | None = None) -> str:
    ic = icon(icon_name, 17, ACCENT) if icon_name else ""
    return f'<div class="sec">{ic}<span>{esc(title)}</span></div>'


def side_section(title: str, icon_name: str) -> str:
    return f'<div class="side-sec">{icon(icon_name, 14, MUTED)}<span>{esc(title)}</span></div>'


def stat(label: str, value: str, hint: str = "", icon_name: str | None = None) -> str:
    ic = icon(icon_name, 13, MUTED) if icon_name else ""
    h = f'<div class="hint">{hint}</div>' if hint else ""
    return (f'<div class="stat"><div class="lbl">{ic}{esc(label)}</div>'
            f'<div class="val">{esc(value)}</div>{h}</div>')


def stats(*cards: str) -> str:
    return f'<div class="stats">{"".join(cards)}</div>'


def badge(ok: bool, text: str) -> str:
    ic = icon("circle-check" if ok else "circle-x", 13, OK if ok else BAD)
    return f'<span class="badge {"ok" if ok else "bad"}">{ic}{esc(text)}</span>'


def prob_bars(classes, probs) -> str:
    k = max(range(len(probs)), key=lambda i: probs[i])
    rows = []
    for i, (c, p) in enumerate(zip(classes, probs)):
        rows.append(f'<div class="bar-row{" top" if i == k else ""}"><span>{esc(c)}</span>'
                    f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%">'
                    f'</div></div><span class="pct">{p * 100:.1f}%</span></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def empty(text: str, icon_name: str) -> str:
    return (f'<div class="empty">{icon(icon_name, 22, "#a3a3a8")}'
            f'<div style="margin-top:0.5rem">{esc(text)}</div></div>')
