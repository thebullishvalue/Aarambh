"""
Aarambh — reusable UI components: panels, metric cards, chips, tables, the
tape, and the read card.
आरंभ (Aarambh) — "Beginning"

Ported from Arthagati (itself ported from Tattva) so the family reads as one
product. The read card follows Tattva's anatomy: a state, whether its record
licenses leaning on it, then the evidence row by row, never multiplied into a
score.

UI — "Graphite" institutional terminal design language (see ui/theme.py).

Every function here emits markup for classes defined in ui/theme.css and
nothing else: no inline colours, no inline type. If a component needs a new
look, the rule belongs in the stylesheet, so the light theme keeps working
as a token swap rather than needing a parallel set of Python branches.
"""

from __future__ import annotations

import datetime as _dt
import html as html_mod
import re
import re as _re
from contextlib import contextmanager as _contextmanager
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
from streamlit.components.v1 import html as _components_html


# ── SVG Icons (inline, no external deps) — with ARIA labels for accessibility

ICONS = {
    "chart":      '<svg aria-label="Chart icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "cube":       '<svg aria-label="Cube icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>',
    "target":     '<svg aria-label="Target icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "layers":     '<svg aria-label="Layers icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "bar-chart":  '<svg aria-label="Bar chart icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "activity":   '<svg aria-label="Activity icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "crosshair":  '<svg aria-label="Crosshair icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/><line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/></svg>',
    "cpu":        '<svg aria-label="CPU icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "zap":        '<svg aria-label="Zap icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "shield":     '<svg aria-label="Shield icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "grid":       '<svg aria-label="Grid icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>',
    "database":   '<svg aria-label="Database icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
    "trending":   '<svg aria-label="Trending icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
    "eye":        '<svg aria-label="Eye icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
    "play":       '<svg aria-label="Play icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polygon points="10 8 16 12 10 16 10 8"/></svg>',
    "chevron-right": '<svg aria-label="Expand icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"/></svg>',
    "sun":        '<svg aria-label="Light mode icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>',
    "moon":       '<svg aria-label="Dark mode icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
    "download":   '<svg aria-label="Download icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    "briefcase":  '<svg aria-label="Portfolio icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>',
    "compass":    '<svg aria-label="Regime icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
    "rocket":     '<svg aria-label="Strong Bull icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09z"/><path d="m12 15-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-3 11a22.35 22.35 0 0 1-4 2z"/><path d="M9 12H4s.55-3.03 2-4.5c1.62-1.63 5-2.5 5-2.5"/><path d="M12 15v5s3.03-.55 4.5-2c1.63-1.62 2.5-5 2.5-5"/></svg>',
    "trending-up": '<svg aria-label="Bull icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "trending-down": '<svg aria-label="Bear icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/></svg>',
    "arrow-up-right": '<svg aria-label="Weak Bull icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="7" y1="17" x2="17" y2="7"/><polyline points="7 7 17 7 17 17"/></svg>',
    "arrow-down-right": '<svg aria-label="Weak Bear icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="7" y1="7" x2="17" y2="17"/><polyline points="17 7 17 17 7 17"/></svg>',
    "arrow-up":   '<svg aria-label="Up" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>',
    "arrow-down": '<svg aria-label="Down" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><polyline points="19 12 12 19 5 12"/></svg>',
    "move-horizontal": '<svg aria-label="Chop icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="18 8 22 12 18 16"/><polyline points="6 8 2 12 6 16"/><line x1="2" y1="12" x2="22" y2="12"/></svg>',
    "alert-triangle": '<svg aria-label="Crisis icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "help-circle": '<svg aria-label="Unknown icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "circle":     '<svg aria-label="Circle" role="img" viewBox="0 0 24 24" fill="currentColor" stroke="none"><circle cx="12" cy="12" r="10"/></svg>',
    "check-circle": '<svg aria-label="Check" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "scale":      '<svg aria-label="Weighting icon" role="img" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h18"/></svg>',
}


#: The app's single icon drawing style. Every icon is normalised to these by
#: ``get_icon`` regardless of what its own SVG literal declares — the set was
#: pasted in over time and carries three different stroke weights and a mix of
#: butt/round terminals, which is exactly how an icon set stops reading as a
#: set. One weight, round terminals, no fills.
ICON_STROKE = 1.6
_ICON_LINECAP = "round"


def get_icon(name: str, size: int = 18, stroke_width: float | None = None) -> str:
    """Return an SVG icon normalised to the app's one icon style.

    ``stroke_width`` is accepted for call sites that predate ``ICON_STROKE``
    but is deliberately clamped: the two callers that passed 1.8 and 2 were
    drawing the same icons as everything else, one and two notches heavier,
    inside components that sat side by side.
    """
    import re
    base_svg = ICONS.get(name, ICONS["chart"])

    # Strip whatever the literal declared, so the result cannot inherit a
    # per-icon weight or terminal style.
    # Only on the outer <svg> tag: <rect> carries its own width/height, and
    # stripping those drew the cpu / grid / briefcase icons blank or dotted.
    head, sep, body = base_svg.partition(">")
    for attr in ("width", "height", "stroke-width", "stroke-linecap", "stroke-linejoin"):
        head = re.sub(rf'\s+{attr}="[^"]*"', "", head)
    for attr in ("stroke-width", "stroke-linecap", "stroke-linejoin"):
        body = re.sub(rf'\s+{attr}="[^"]*"', "", body)
    base_svg = head + sep + body

    sw = ICON_STROKE if stroke_width is None else min(float(stroke_width), 1.75)
    return base_svg.replace(
        "<svg",
        f'<svg width="{size}" height="{size}" stroke-width="{sw}" '
        f'stroke-linecap="{_ICON_LINECAP}" stroke-linejoin="{_ICON_LINECAP}"',
    )


def render_section_header(
    title: str,
    description: str = "",
    icon: str = "chart",
    accent: str = "",
) -> None:
    """Render a styled section header with icon, title, and optional description.

    Args:
        title: Section title (rendered uppercase).
        description: Optional one-line description below title.
        icon: Key from ICONS dict.
        accent: CSS color class — "", "cyan", "emerald", "violet", "rose".
    """
    svg = get_icon(icon, size=16)
    icon_class = f"icon {accent}" if accent else "icon"
    hdr_class = f"section-hdr {accent}" if accent else "section-hdr"
    # `.desc` is a DIRECT child of the header, not nested inside `.text`. The
    # header is a two-row grid — icon and title on row 1, description on row 2
    # under the title — and a nested description is not a grid item, so it
    # could not be placed and fell back to flowing under the title with its
    # own margin. That is the gap that made the subtitle read as a detached
    # paragraph.
    desc_html = f'<div class="desc">{_glue(html_mod.escape(description))}</div>' if description else ""
    st.markdown(
        f'<div class="{hdr_class}">'
        f'<div class="{icon_class}">{svg}</div>'
        f'<div class="text"><h3>{_glue(html_mod.escape(title))}</h3></div>'
        f'{desc_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sub_header(title: str) -> None:
    """A labelled division INSIDE a section — one tier below a section header.

    Mono micro-label, no icon, no rule. Used where a section has two named
    parts (Diagnostics' "Importance Over Time" above its history table), which
    the tab files had been hand-rolling as inline-styled divs at three
    different sizes.
    """
    st.markdown(f'<div class="sub-head">{_glue(html_mod.escape(title))}</div>',
                unsafe_allow_html=True)


def render_control_hint(text: str) -> None:
    """Render the canonical terse helper caption beneath a control.

    This is the single source of truth for the "sub-control hint" tier — the
    uppercase micro-caption used beneath a control or a chart. Use it instead of ``st.caption``
    for control helper text so the sidebar/tab fine-print stays one coherent
    visual hierarchy. Keep the text terse and ``·``-separated.
    """
    st.markdown(
        f'<div class="control-hint">{_glue(html_mod.escape(text))}</div>',
        unsafe_allow_html=True,
    )


def render_note(text: str) -> None:
    """The one caption tier — a note under a chart, table or control.

    Replaces bare ``st.caption`` everywhere. Streamlit's caption renders in
    its own sans face at its own size with its own margin, so eight of them
    scattered across four tab files read as eight different kinds of aside.
    This is the same object as ``render_control_hint`` (identical styling on
    purpose) named for its other use, so a reader of the tab code does not
    have to know that "control hint" also means "chart footnote".
    """
    st.markdown(
        f'<div class="control-hint">{text}</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════
#  PANEL SYSTEM — one anatomy for every framed thing in the app
# ═══════════════════════════════════════════════════════════════════════
#
# A panel is: header (title / context, meta and chip right) · body · footer.
# Charts, tables and embedded iframes all use it, so a screen mixing them
# reads as one grid instead of as several products sharing a page.
#
# It is a real ``st.container`` rather than an HTML string because the body
# holds WIDGETS — a Plotly figure, a components.v1 iframe — which no amount
# of markdown can wrap. The container carries `key="panel-<id>"`, and
# theme.css styles `[class*="st-key-panel-"]`.

def _glue(html: str) -> str:
    """Running text that breaks after a dot, never before it, and never inside a date, a "\u2265 1" or a rupee figure."""
    html = re.sub(r"(\u20b9[\d.,]+) (L|Cr)\b", "\\1\u00a0\\2", html)
    html = re.sub(r"\b(\d{1,2}) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b(?: (\d{4}|\d{2})\b(?![.,:]\d))?",
                  lambda m: "\u00a0".join(g for g in m.groups() if g), html)
    html = re.sub(r"(?:(?<= )([A-Za-z]) )?([\u2265\u2264]) (?=[\d\u20b9])",
                  lambda m: (m[1] + "\u00a0" if m[1] else "") + m[2] + "\u00a0", html)
    html = re.sub(r"(?<=[ (])([tp]) (?=[+\u2212-]?\d)", "\\1\u00a0", html)
    return re.sub(r"([+\u2212-])\u20b9", "\\1\u2060\u20b9", html).replace(" \u00b7 ", "\u00a0\u00b7 ")


def _own_case(html: str) -> str:
    """Escaped heading text whose Greek letters keep their case: headings are set in capitals, and σ became Σ, a sum."""
    # The mono face draws a combining hat beside its letter, so the hat is laid over it.
    html = re.sub(r"([α-ω])\u0302", r'\1<span style="position:absolute;left:0">ˆ</span>', html)
    return re.sub(r"[α-ω](<span [^>]*>ˆ</span>)?", r'<span style="text-transform:none;position:relative">\g<0></span>', html)


def _phrases(text) -> str:
    """Escaped, with each part of "A · B · C" kept whole, so a line that wraps breaks at a dot."""
    parts = _own_case(html_mod.escape(str(text))).split(" · ")
    if len(parts) == 1:
        return parts[0]
    return " ".join(f'<span class="phrase">{p}{chr(0xa0) + "·" if i < len(parts) - 1 else ""}</span>'
                    for i, p in enumerate(parts))


def render_panel_header(
    title: str = "",
    *,
    context: str = "",
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
) -> None:
    """Render a panel header.

    ``title`` — what the panel shows. Omit it when the section header
    directly above already names the panel; a panel header that restates the
    section header is a second title, not a header.
    ``context`` — the panel's own metadata (instrument, window, units).
    ``meta``/``chip`` — right-aligned status: as-of, source, freshness.
    """
    if not (title or context or meta or chip):
        return
    left = ""
    if title:
        left += f'<span class="ph-title">{html_mod.escape(title)}</span>'
    if context:
        left += f'<span class="ph-context">{_phrases(context)}</span>'
    right = ""
    if meta:
        right += f'<span>{html_mod.escape(meta)}</span>'
    if chip:
        right += render_chip(chip[0], chip[1], as_html=True) or ""
    st.markdown(
        f'<div class="panel-hdr"><div class="ph-left">{left}</div>'
        f'<div class="ph-right{" on" if right else ""}">{right}</div></div>',
        unsafe_allow_html=True,
    )


@_contextmanager
def panel(
    key: str,
    title: str = "",
    *,
    context: str = "",
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
    footer: str = "",
    window: bool = False,
    actions=None,
):
    """Context manager wrapping any content in the shared panel chrome.

    ``with panel("fvo-fairvalue", context="GOLD · 6M"): st.plotly_chart(...)``

    Use it directly for anything that is neither a chart nor a table (an
    embedded widget, a bespoke layout) so that thing still belongs to the
    system rather than sitting on the page unframed.

    ``actions`` draws the buttons that act on what the panel holds, such as a table's download, on the
    panel's foot band; ``footer`` then stands on the same band, to their left.
    """
    with st.container(key=f"panel-{key}"):
        if window:
            # A widget cannot live inside the header's HTML string, so the
            # header and the control are emitted as two siblings of one
            # container, and `.st-key-panelrow-*` turns that container's
            # vertical block into a centred row. Columns were the obvious
            # choice here and the wrong one: `stColumn` computes to zero
            # height, so the header hung 8px off the control's centre line and
            # no amount of override CSS pulled it back. Siblings in a single
            # flex row centre against each other by construction.
            with st.container(key=f"panelrow-{key}"):
                render_panel_header(title, context=context, meta=meta, chip=chip)
                render_window_control(key)
        else:
            render_panel_header(title, context=context, meta=meta, chip=chip)
        yield
        if actions:
            with panel_foot(key, footer):
                actions()
        elif footer:
            st.markdown(f'<div class="panel-foot">{footer}</div>', unsafe_allow_html=True)


def panel_foot(key: str, note: str = ""):
    """The band that closes a panel holding something to press: ``note`` (escaped HTML) on the left, what the
    caller draws on the right."""
    foot = st.container(key=f"footband-{key}", horizontal=True, gap="small", vertical_alignment="center",
                        horizontal_alignment="right")
    if note:
        foot.markdown(f'<div class="foot-note">{_glue(note)}</div>', unsafe_allow_html=True)
    return foot


def default_chart_context(units: str = "") -> str:
    """The context line every chart panel gets for free: instrument · window.

    Read from session state rather than threaded through eighteen call sites,
    which is both less plumbing and strictly more correct — a context built
    from the same keys the command bar reads cannot disagree with it.
    """
    parts = [
        str(st.session_state.get("active_instrument", "") or "").upper(),
        str(st.session_state.get("tf_selected", "") or ""),
    ]
    if units:
        parts.append(units)
    return " · ".join(p for p in parts if p)


def render_chart_panel(
    fig,
    key: str,
    title: str = "",
    *,
    units: str = "",
    context: str | None = None,
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
    footer: str = "",
    window: bool = False,
) -> None:
    """Render a Plotly figure inside the shared panel chrome.

    The ONE way a chart reaches the screen in this app. Every call passes the
    same ``PLOTLY_CONFIG``, which is what removes the stock Plotly toolbar and
    its logo — previously eighteen of the app's charts shipped Plotly's own
    chrome, complete with a link out to plotly.com.

    ``title`` is normally EMPTY. Every chart in this app already sits under a
    ``render_section_header`` that names it and explains how to read it; a
    panel title would be that title again, four pixels lower. What the section
    header cannot say is which instrument and window the plot is actually
    drawn on, so that is what the panel header carries — supplied
    automatically from session state, with ``units`` appended.
    """
    from ui.theme import PLOTLY_CONFIG, fix_hover_formats   # local: avoids a circular import
    ctx = default_chart_context(units) if context is None else context
    with panel(key, title, context=ctx, meta=meta, chip=chip, footer=footer,
               window=window):
        fix_hover_formats(fig)
        st.plotly_chart(fig, width="stretch", key=f"chart-{key}", config=PLOTLY_CONFIG)


def render_window_control(key: str = "window") -> None:
    """The chart-window selector, rendered inside a panel header.

    It used to sit in a toolbar strip docked under the command bar — page
    chrome, physically distant from the thing it changes. A control that
    reframes a chart belongs ON that chart, so it now renders in the panel
    header, right-aligned opposite the panel's context line.

    All charts on a page share one window, so exactly one panel per page
    carries the control (``render_chart_panel(..., window=True)``). It writes
    the shared ``tf_selected`` key that the page's series filtering reads.
    """
    from config import DEFAULT_TIMEFRAME, TIMEFRAMES
    # 1W is omitted: five sessions cannot show the gap's shape. It stays a valid
    # key in config for any caller that wants it.
    options = [tf for tf in TIMEFRAMES if tf != "1W"]
    if st.session_state.get("tf_selected") not in options:
        st.session_state["tf_selected"] = DEFAULT_TIMEFRAME

    # The choice lives in a plain session key (tf_selected); each page's control only shows it.
    # As one shared widget key it lost its value on every page change (Streamlit keys a widget
    # by page as well as name, and drops the state of any widget a run does not draw), so a
    # chart page reached from another showed a window control with nothing selected. Each
    # panel's control now has its own key, starts from the choice, and writes it back.
    choice = st.session_state["tf_selected"]
    wkey = f"tf_{key}"

    st.session_state[wkey] = choice      # the lit segment pressed again gives None: it stays lit (no default: Streamlit then warns)

    def _sync() -> None:
        picked = st.session_state.get(wkey)
        if picked is not None:
            st.session_state["tf_selected"] = picked

    picked = st.segmented_control(
        "Window", options, key=wkey, label_visibility="collapsed", on_change=_sync,
        help="Chart window. Applies to every plot on this page; fair value "
             "and the record are always computed on the full history.",
    )
    if picked != choice:            # the chosen segment clicked off, or a stale state: show the choice
        del st.session_state[wkey]
        st.rerun()


def render_loading_skeleton(
    key: str,
    *,
    rows: int = 1,
    height: int = 220,
    title: str = "",
    context: str = "",
) -> None:
    """A panel-shaped placeholder at the size of the thing that is coming.

    Sized to the final content so the layout does not jump when the real
    panel replaces it. ``rows=1, height=N`` is the chart case (one block);
    ``rows=N`` is the table case (a header rule plus N row bars).
    """
    with panel(key, title, context=context):
        if rows <= 1:
            body = f'<div class="skeleton" style="height:{height}px"></div>'
        else:
            body = ('<div class="skeleton sk-head"></div>'
                    + "".join('<div class="skeleton sk-row"></div>' for _ in range(rows)))
        st.markdown(f'<div class="skeleton-body">{body}</div>', unsafe_allow_html=True)


def render_table_panel(
    df,
    key: str,
    title: str = "",
    *,
    units: str = "",
    context: str | None = None,
    meta: str = "",
    chip: "tuple[str, str] | None" = None,
    footer: str = "",
    window: bool = False,
    actions=None,
    **table_kwargs,
) -> None:
    """Render a DataFrame inside the shared panel chrome.

    Same header anatomy — and the same ``units``/``context`` contract — as
    ``render_chart_panel``, deliberately, so a table and a chart sitting side
    by side are visibly the same kind of object.

    ``units`` MUST be declared here rather than left to ``**table_kwargs``:
    without it, every ``units=`` at a call site fell through to
    ``render_data_table``, which has no such parameter, and the page died with
    ``render_data_table() got an unexpected keyword argument 'units'``.
    Remaining kwargs still pass through to the table renderer.
    """
    ctx = default_chart_context(units) if context is None else context
    with panel(key, title, context=ctx, meta=meta, chip=chip, footer=footer, actions=actions,
               window=window):
        render_data_table(df, **table_kwargs)


def render_chart_error(key: str, title: str, reason: str) -> None:
    """A failed chart keeps its panel and explains itself inside it.

    A chart that cannot draw must not vanish — a missing panel reads as "there
    was nothing to show", which is a different claim from "this could not be
    computed" and the wrong one to make silently.
    """
    with panel(key, title, chip=("UNAVAILABLE", "warning")):
        st.markdown(
            f'<div class="panel-state">{html_mod.escape(reason)}</div>',
            unsafe_allow_html=True,
        )


def render_chip(label: str, tone: str = "neutral", *, as_html: bool = False) -> str | None:
    """Render (or return) a status chip — one badge system for the whole app.

    ``tone``: ``accent`` / ``success`` / ``danger`` / ``warning`` / ``info`` /
    ``neutral``. Used for analog-tier badges, session/freshness state, and
    any other "state in a word" reading (previously several one-off HTML
    blocks with their own colour logic). Pass ``as_html=True`` to get the raw
    ``<span>`` back for composition inside a larger ``st.markdown`` call
    (e.g. ``render_top_bar``) instead of rendering it standalone.
    """
    html = f'<span class="chip chip-{html_mod.escape(tone)}">{html_mod.escape(label)}</span>'
    if as_html:
        return html
    st.markdown(html, unsafe_allow_html=True)
    return None


def metric_card_html(
    label: str,
    value: str,
    subtext: str = "",
    color_class: str = "neutral",
    tooltip: str = "",
    icon: str = "",
) -> str:
    """The metric card's markup, as a string.

    Split out from ``render_metric_card`` so ``render_kpi_strip`` can compose a
    whole row into ONE grid rather than one card per Streamlit column — see the
    note there for why that matters.
    """
    tooltip_html = ""
    if tooltip:
        tooltip_html = (
            f'<div class="metric-tooltip" data-tooltip="{html_mod.escape(tooltip)}">'
            f'<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
            f'<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
            f'<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
            f'<span class="metric-tooltip-text">{html_mod.escape(tooltip)}</span>'
            f'</div>'
        )
    sub_html = f'<div class="sub-metric">{_glue(html_mod.escape(subtext))}</div>' if subtext else ""
    icon_html = f'<span class="card-icon">{get_icon(icon, size=12)}</span> ' if icon else ""
    return (
        f'<div class="metric-card {html_mod.escape(color_class)}">'
        f'<span class="label">{icon_html}{_own_case(_glue(html_mod.escape(label)))}</span>'
        f"{_figure(value)}"
        f'{sub_html}{tooltip_html}</div>'
    )


def _figure(value) -> str:
    """A card's value, with its longest word's length: theme.css sets the row smaller when that would not fit."""
    text = str(value)
    longest = min(20, max((len(word) for word in text.split(" ")), default=0))
    return f'<h2 class="n{longest}" data-n="{longest}"><span>{html_mod.escape(text)}</span></h2>'


def render_metric_card(
    label: str,
    value: str,
    subtext: str = "",
    color_class: str = "neutral",
    tooltip: str = "",
    icon: str = "",
) -> None:
    """Render a single metric card.

    For a ROW of them use ``render_kpi_strip``, which lays the set out as one
    grid so the cards are the same height whatever their copy runs to.

    color_class: "neutral", "accent", "success", "danger", "warning", "info".
    """
    st.markdown(
        metric_card_html(label, value, subtext, color_class, tooltip, icon),
        unsafe_allow_html=True,
    )


def _grid_steps(n: int, cap: int) -> tuple[int, int]:
    """Column counts for a set of ``n`` cards: (wide, mid).

    Both DIVIDE ``n``, so every row of the grid is full and the set never ends
    in an orphan. `auto-fit` cannot promise that — it packs as many tracks as
    fit and leaves the remainder on a row of its own, which is how a six-card
    strip lands 4 + 2 and a four-card one lands 3 + 1.
    """
    divisors = [d for d in range(1, n + 1) if n % d == 0]
    wide = max([d for d in divisors if d <= cap] or [1])
    # The mid step is the largest divisor of n that is 2 or 3. When n has none
    # — a prime count like 5 — the strip KEEPS its wide layout down to the
    # single-column break rather than collapsing to 1: five cards across a
    # ~1000px content area is ~200px each, which is above the legibility floor
    # the column system already works to. Dropping to 1-up there would be five
    # full-bleed slabs, which is worse than the thing it avoids.
    mid = max([d for d in divisors if d < wide and 2 <= d <= 3] or [wide])
    return wide, mid


def render_kpi_strip(items: list[dict], *, max_cols: int = 5, key: str = "kpi-strip") -> None:
    """Lay out metric cards as ONE grid.

    Each item is the keyword set ``metric_card_html`` takes: ``label``,
    ``value``, and optionally ``subtext``/``color_class``/``tooltip``/``icon``.

    This was ``st.columns`` + one ``st.markdown`` per card, and the cards came
    out RAGGED — a value that wrapped to two lines ("Volatile Trend") or a
    subtext that ran long ("1,246 rows from 2021-08-05") stood its card taller
    than the five beside it. The equal-height rules in theme.css chain from the
    column down through every wrapper to the card, and Streamlit inserts an
    anonymous flex row between ``stMarkdown`` and ``stMarkdownContainer`` that
    the chain does not name — so the chain broke one level above the card and
    each one sized to its own content.

    A grid of plain divs has no wrapper to break. The cards are static HTML and
    gain nothing from a Streamlit container, which is the same call the landing
    page's system and outcome grids already make. ``align-items: stretch`` and
    the card's own ``height: 100%`` then make the row uniform by construction.
    """
    if not items:
        return
    wide, mid = _grid_steps(len(items), max_cols)
    cards = "".join(
        metric_card_html(
            label=i.get("label", ""), value=i.get("value", ""),
            subtext=i.get("subtext", ""), color_class=i.get("color_class", "neutral"),
            tooltip=i.get("tooltip", ""), icon=i.get("icon", ""),
        )
        for i in items
    )
    st.markdown(
        f'<div class="kpi-grid of{len(items)}" style="--kpi-cols:{wide};--kpi-cols-mid:{mid}">'
        f'{cards}</div>',
        unsafe_allow_html=True,
    )


def _cfg():
    import config  # local: config imports the engine package, components must not at import time
    return config


def _split_mark(title: str = "") -> tuple[str, str]:
    """(plain, accent) halves of the product mark — the accent half carries the colour."""
    c = _cfg()
    squash = lambda t: "".join(t.split()).upper()  # noqa: E731 — ignore any kind of space
    if not title or squash(title) == squash(c.MARK_HEAD + c.MARK_TAIL):
        return c.MARK_HEAD, c.MARK_TAIL
    return (title[:5], title[5:]) if len(title) > 5 else (title, "")


def render_header(title: str, tagline: str) -> None:
    """Render the cold-start masthead.

    Stacked, not inline: the mark reads at display size on its own line and
    the tagline sits under it as a rule-delimited subtitle. Inline (the
    previous arrangement) the two competed for the same optical line and the
    mark ended up the same size as a section heading — which is what a
    masthead must not be, since it is the only thing on a cold-start screen
    that says what the application is.
    """
    head, tail = _split_mark(title)
    st.markdown(
        f'<div class="premium-header">'
        f'<div class="title">{html_mod.escape(head)}'
        f'<span class="accent-ink">{html_mod.escape(tail)}</span></div>'
        f'<div class="tagline">{html_mod.escape(tagline)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_nav_brand(title: str = "", tagline: str = "") -> None:
    """Render the control rail's brand block.

    The mark is split so the second half carries the accent — a product mark
    that is one flat colour reads as a heading, not as a mark. Left-aligned
    (not centred) because everything below it in the rail is left-aligned,
    and a centred mark over a left-aligned column is the single most common
    tell of a template.
    """
    head, tail = _split_mark(title)
    tagline = tagline or _cfg().TAGLINE
    own, _, what = tagline.partition(" · ")
    st.markdown(
        f'<div class="nav-brand">'
        f'<div class="mark">{html_mod.escape(head)}'
        f'<span class="accent-ink">{html_mod.escape(tail)}</span></div>'
        f'<div class="tagline"><span>{html_mod.escape(own)}</span><span class="what"> · {html_mod.escape(what)}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _short(words: "str | tuple[str, str] | None") -> str:
    """A fact's shorter name, and shorter value, for the band alone: the bar itself does not show them."""
    label, value = words if isinstance(words, tuple) else (words, "")
    return "".join(f'<span class="{c}">{html_mod.escape(w)}</span>' for c, w in (("cb-short", label), ("cb-brief", value)) if w)


def render_top_bar(
    *,
    target: str = "",
    eyebrow: str = "Instrument",
    price: float | None = None,
    change_pct: float | None = None,
    status_label: str = "",
    status_tone: str = "neutral",
    meta: str = "",
    meta_items: "list[tuple[str, str]] | None" = None,
    open_strip: bool = False,
    band: "dict[str, str | tuple[str, str]] | None" = None,
    band_keep: bool = False,
) -> None:
    """Render the command bar — the first element on every page.

    Reading order left to right is *identity → value → trust*: which
    instrument, what it is worth, and whether the data behind that is
    current. Nothing renders above this bar; data-quality notices that used
    to sit on top of the page now hang below it in the notice rail, so the
    instrument is always the first thing on screen.

    ``target``/``price``/``change_pct`` describe the active instrument (omit
    price/change when unresolved, e.g. before the target column has loaded).
    ``status_label``/``status_tone`` render as one chip summarising freshness
    at a glance — the full explanation lives in the notice rail below.
    ``meta_items`` are the facts, two to six key/value pairs in a row of cells,
    the as-of date last; ``meta`` is the legacy single-caption form and is
    folded into them. Where each part stands at which width: theme.css, "TWO BANDS". ``open_strip=True`` leaves the bottom corners square
    for a ``toolbar_strip`` to dock flush underneath.

    ``band`` names the facts that go up with the headline value to the band over the page once this bar has scrolled away
    (theme.py, _BAND_JS), each with the shorter label it takes there ("" for its own), or that and a shorter value for a phone. ``band_keep``: the status is not
    about the data's age, so on a phone it does not take a fact's place.
    """
    instrument_html = ""
    if target:
        instrument_html = (
            f'<div class="cb-instrument">'
            f'<span class="eyebrow">{html_mod.escape(eyebrow)}</span>'
            f'<span class="sym">{_phrases(target)}</span>'
            f'</div>'
        )
    quote_html = ""
    if price is not None:
        # `change_pct` is in PERCENT POINTS (-0.42 == -0.42%), the same unit it
        # is printed in. It used to arrive as a fraction and be formatted with
        # "%.2f%%", so every sub-1% session — i.e. most of them — printed as
        # "0.00%". Flat band is a half basis point.
        chg = change_pct if change_pct is not None else 0.0
        chg_cls = "up" if chg > 0.005 else "down" if chg < -0.005 else "flat"
        arrow = "▲" if chg_cls == "up" else "▼" if chg_cls == "down" else "▬"
        # Arrow carries the sign, so the number is unsigned — "▼ 0.42%", not
        # "▼ -0.42%". Direction is stated twice (glyph + colour) and never by
        # colour alone, for red/green deficiency.
        chg_html = (
            f'<span class="chg {chg_cls}">{arrow} {abs(chg):.2f}%</span>'
            if change_pct is not None else ""
        )
        quote_html = (
            f'<div class="cb-quote"><span class="px">{price:,.2f}</span>{chg_html}</div>'
        )

    items = list(meta_items or [])
    band = band or {}
    if meta:
        items.append(("As of", meta.replace("As of ", "")))
    meta_html = "".join(
        f'<div class="cb-meta{" lead" * (k in band)}"><span class="k">{html_mod.escape(str(k))}</span>'
        f'{_short(band.get(k))}'
        f'<span class="v">{_phrases(v)}</span></div>'
        for k, v in items if v
    )
    chip_html = render_chip(status_label, status_tone, as_html=True) if status_label else ""
    status_html = f'<div class="cb-status">{chip_html}</div>' if chip_html else ""
    facts_html = f'<div class="cb-facts of{meta_html.count("cb-meta")}">{meta_html}</div>' if meta_html else ""
    open_cls = " open" if open_strip else ""
    st.markdown(
        f'<div class="command-bar{open_cls}{" keep" * band_keep}"><div class="cb-in">'
        f'<div class="cb-head">'
        f'<div class="cb-brand"><span class="mark">{html_mod.escape(_cfg().MARK_HEAD)}'
        f'<span class="accent-ink">{html_mod.escape(_cfg().MARK_TAIL)}</span></span>'
        f'<span class="sub">{html_mod.escape(_cfg().SANSKRIT)}</span></div>'
        f'{instrument_html}{quote_html}'
        f'{status_html}'
        f'</div>'
        f'{facts_html}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_notice_rail(notices: "list[dict] | None") -> None:
    """Render queued data-quality notices as a compact rail under the chrome.

    Each notice is ``{"kind": "warning"|"info", "title": str, "body": str}``.
    These used to render as full-width boxes at the very top of the page —
    three of them (stale source, partial session, carried-forward
    predictors) pushed the instrument itself below the fold, so on exactly
    the days the data most needed scrutiny the interface led with an apology
    instead of a price. One row each, severity on the left rule, title and
    explanation on one line: same information, a third of the vertical cost,
    and now BELOW the thing it qualifies rather than above it.
    """
    if not notices:
        return
    rows = "".join(
        f'<div class="notice {html_mod.escape(n.get("kind", "info"))}">'
        f'<div class="n-title">{html_mod.escape(n.get("title", ""))}</div>'
        f'<div class="n-body">{n.get("body", "")}</div>'
        f'</div>'
        for n in notices
    )
    st.markdown(f'<div class="notice-rail">{rows}</div>', unsafe_allow_html=True)


def render_rail_readout(rows: "list[tuple[str, str, str]]") -> None:
    """Render the rail's session readout — ``(label, value, tone)`` rows.

    ``tone`` is "" / "accent" / "long" / "short" / "caution". Values are
    right-aligned and tabular so a changed number is seen rather than read.
    """
    if not rows:
        return
    body = "".join(
        f'<div class="row"><span class="k">{html_mod.escape(str(k))}</span>'
        f'<span class="v {html_mod.escape(tone)}">{html_mod.escape(str(v))}</span></div>'
        for k, v, tone in rows
    )
    st.markdown(f'<div class="rail-readout">{body}</div>', unsafe_allow_html=True)


#: The tape is supplied by the caller (the universe's own index and sectors),
#: so there is no built-in instrument list here.
TICKER_INSTRUMENTS: tuple[str, ...] = ()
_TAPE_ALIAS: dict[str, str] = {}


def _tape_symbol(column: str) -> str:
    """Ticker for a sheet column, as a tape would print it.

    Falls back to a word-boundary-safe abbreviation for anything unmapped,
    because cutting a name mid-word is worse than showing fewer words.
    """
    if column in _TAPE_ALIAS:
        return _TAPE_ALIAS[column]
    out = ""
    for word in column.replace("_", " ").split():
        if len(out) + len(word) + 1 > 12:
            break
        out = f"{out} {word}".strip()
    return (out or column[:12]).upper()


#: Columns whose natural precision is not two decimals. A percentage-point
#: series printed to 2dp is fine; an index level printed to 2dp is noise, and
#: a yield printed to 0dp has lost the reading entirely.
_TAPE_DP: dict[str, int] = {}


def render_ticker(frame, instruments: tuple[str, ...] = TICKER_INSTRUMENTS,
                  seconds_per_item: float = 3.6) -> None:
    """Render the running tape from the already-loaded sheet.

    No additional network call: the frame behind the engine already holds
    every one of these series, so the tape is a view of the data the run is
    using rather than a second, possibly disagreeing, source.

    The track is emitted TWICE and animated to -50%, which is what makes the
    loop seamless — at the moment the first copy leaves the viewport the second
    is exactly where the first began. Duration scales with item count so the
    scroll speed stays constant no matter how many series are listed; a tape
    that accelerates as you add symbols is unreadable.

    Direction is carried by an arrow glyph as well as by colour. Roughly 8% of
    men have red/green colour deficiency, and the sign of a move is the one
    reading here that must never be ambiguous.
    """
    if frame is None or not len(frame):
        return
    cols = [c for c in instruments if c in getattr(frame, "columns", ())]
    if not cols:
        return

    tail = frame[cols].tail(2)
    if len(tail) < 2:
        return
    prev, last = tail.iloc[0], tail.iloc[1]

    items: list[str] = []
    for c in cols:
        try:
            p1, p0 = float(last[c]), float(prev[c])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(p1) and np.isfinite(p0)) or p0 == 0:
            continue
        chg = (p1 / p0 - 1.0) * 100.0
        cls, arrow = (("up", "\u25b2") if chg > 0.005 else
                      ("down", "\u25bc") if chg < -0.005 else ("flat", "\u2022"))
        dp = _TAPE_DP.get(c, 2)
        px = f"{p1:,.{dp}f}"
        items.append(
            f'<span class="tt-item">'
            f'<span class="tt-sym">{html_mod.escape(_tape_symbol(c))}</span>'
            f'<span class="tt-px">{px}</span>'
            f'<span class="tt-chg {cls}" data-arrow="{arrow}">{abs(chg):.2f}%</span>'
            f'</span><span class="tt-sep">|</span>'
        )
    if not items:
        return

    run = "".join(items)
    duration = max(40.0, len(items) * float(seconds_per_item))
    st.markdown(
        f'<div class="ticker" role="marquee" aria-label="Live series tape">'
        f'<details class="tt-hold"><summary aria-label="Pause the tape" title="Pause the tape"></summary></details>'
        f'<div class="tt-track" style="--tt-duration:{duration:.0f}s">{run}<span class="tt-copy" aria-hidden="true">{run}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(
    title: str,
    body: str,
    *,
    eyebrow: str = "",
    action_label: str = "",
) -> None:
    """Render a professional, icon-free empty/degraded state.

    One system for every "nothing to show yet" moment in the app — cold
    start (no data loaded), "no weights yet", "no usable precedent", short-
    history guards — rather than each tab hand-rolling its own notice.
    ``body`` may carry simple inline HTML (``<strong>``, line breaks), same
    convention as ``render_interpretation_card``. ``action_label`` is a short
    hint at what to do next (e.g. "Pick a target in the sidebar, then Run
    Analysis"), not a real button — the actual control lives wherever it
    already does (sidebar, etc.); this just points at it.
    """
    eyebrow_html = f'<div class="es-eyebrow">{html_mod.escape(eyebrow)}</div>' if eyebrow else ""
    action_html = f'<div class="es-action">{html_mod.escape(action_label)}</div>' if action_label else ""
    st.markdown(
        f'<div class="empty-state">'
        f'{eyebrow_html}'
        f'<div class="es-title">{html_mod.escape(title)}</div>'
        f'<div class="es-body">{body}</div>'
        f'{action_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_info_box(title: str, content: str, color: str = "cyan") -> None:
    """Render an info box. ``color`` is applied as a modifier class (cyan / amber /
    emerald / rose / violet) so callers can theme it; was previously ignored."""
    st.markdown(
        f'<div class="info-box {html_mod.escape(color)}">'
        f"<h4>{html_mod.escape(title)}</h4>"
        f"<p>{_glue(html_mod.escape(content))}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_interpretation_card(
    title: str,
    body: str,
    color: str = "neutral",
) -> None:
    """Render a state-aware interpretation card — terminal readout style.

    Args:
        title: Short state label (e.g. "NEUTRAL", "STRONG OVERSOLD").
        body: One-paragraph explanation (raw HTML allowed — caller is trusted).
        color: Semantic color — "neutral", "success", "danger", "warning", "info".
    """
    st.markdown(
        f'<div class="interp-card {html_mod.escape(color)}">'
        f'<div class="interp-title">{html_mod.escape(title)}</div>'
        f'<div class="interp-body">{body}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# (``render_nishkarsh_signal_card`` lived here. It was a thin wrapper that
# called build_hero_verdict with a signature three rewrites out of date, had no
# callers anywhere in the app, and would have raised TypeError if one had
# appeared.)


# ── Data-table styling tokens ──────────────────────────────────────────
# render_data_table renders into an isolated components.v1.html iframe, which
# does NOT inherit the app's CSS variables — so the theme values it needs are
# mirrored here as literals, in BOTH a dark and light set. Any change to the
# corresponding --token in theme.css/ui.theme.LIGHT_TOKENS has to be made
# here too; there is no way around that while the table lives in an iframe,
# and a stale colour here is the visible symptom. Header rule/hover use the
# primary ACCENT (not amber — amber is caution/warning only in this system).
_TABLE_TOKENS_DARK = {
    "ink_primary":   "#E1E7F0",   # --ink
    "ink_tertiary":  "#B0B9C6",   # --ink-tertiary
    "border":        "rgba(255, 255, 255, 0.14)",   # --line
    "border_subtle": "rgba(255, 255, 255, 0.07)",   # --line-faint
    "accent":        "#9DBDF9",   # --accent
    "emerald":       "#5CDDBB",   # --long   (positive numeric cells)
    "rose":          "#F4A39C",   # --short  (negative numeric cells)
    "accent_border": "rgba(157, 189, 249, 0.34)",
    "accent_hover":  "rgba(157, 189, 249, 0.08)",
    "row_odd":       "rgba(255, 255, 255, 0.015)",
    "row_even":      "transparent",
    "surface_a":     "#1C2025",   # --surface-1
    "surface_b":     "#1C2025",
    "header_a":      "#262B32",   # --surface-2
    "header_b":      "#262B32",
}
_TABLE_TOKENS_LIGHT = {
    "ink_primary":   "#141920",   # --ink
    "ink_tertiary":  "#444E5B",   # --ink-tertiary
    "border":        "rgba(15, 23, 42, 0.18)",   # --line
    "border_subtle": "rgba(15, 23, 42, 0.08)",   # --line-faint
    "accent":        "#114C8C",   # --accent
    "emerald":       "#07594A",   # --long   (positive numeric cells)
    "rose":          "#8A1F3B",   # --short  (negative numeric cells)
    "accent_border": "rgba(17, 76, 140, 0.34)",
    "accent_hover":  "rgba(17, 76, 140, 0.08)",
    "row_odd":       "rgba(15, 23, 42, 0.022)",
    "row_even":      "transparent",
    "surface_a":     "#FFFFFF",   # --surface-1
    "surface_b":     "#FFFFFF",
    "header_a":      "#F3F5F8",   # --surface-2
    "header_b":      "#F3F5F8",
}


def _table_tokens() -> dict:
    """Active-theme token set for the iframe-isolated data table."""
    return _TABLE_TOKENS_LIGHT if st.session_state.get("theme") == "light" else _TABLE_TOKENS_DARK

#: Webfont the iframe must import for itself, for the same isolation reason.
_TABLE_FONTS = ("https://fonts.googleapis.com/css2?"
                "family=JetBrains+Mono:wght@400..700&display=swap")

#: The signs those files leave out, ₹ among them: the page's own block (ui/theme.css, SIGNS).
_TABLE_SIGNS = _re.search(r"/\* SIGNS.*?\*/(.*?)/\* end of SIGNS", Path(__file__).with_name("theme.css").read_text(encoding="utf-8"), _re.S)[1]


# ═══════════════════════════════════════════════════════════════════════
#  THE READ — state, record, evidence (Tattva's anatomy)
# ═══════════════════════════════════════════════════════════════════════
#
# The card makes ONE statement — where breadth is — and says whether that
# reading's own history in this universe licenses leaning on it. The rows under
# it are the oscillators behind the statement, each shown on its own scale
# with the number behind it. They are not added up: nothing here is a score.

def render_hero_card(verdict: dict) -> None:
    """Render the read: the state, whether its record supports leaning on it, then the evidence.

    ``verdict`` is built by ``ui.verdict.build_read`` — pure data in, so the
    layout cannot invent a number the engine did not produce.
    """
    trust = verdict["trust"]
    chip_style = {
        "favourable":   ("var(--long)", "var(--long-fill)"),
        "unfavourable": ("var(--short)", "var(--short-fill)"),
        "normal":       ("var(--ink-secondary)", "var(--surface-2)"),
        "norecord":     ("var(--ink-tertiary)", "var(--surface-2)"),
    }.get(trust["tier"], ("var(--ink-tertiary)", "var(--surface-2)"))
    action = verdict["action"]
    tier_color = {"favourable": "var(--long)", "unfavourable": "var(--short)"}.get(
        action["level"], "var(--ink-secondary)")

    rows = "".join(
        f'<div class="hero-gate">'
        f'<span class="hero-gate-name">{html_mod.escape(g["title"])}</span>'
        f'<span class="hero-gate-bar"><i style="width:{max(2, round(g["value"] * 100))}%;'
        f'background:{"var(--short)" if g["tone"] == "against" else "var(--long)" if g["tone"] == "supports" else "var(--ink-quaternary)"};">'
        f'</i></span>'
        f'<span class="hero-gate-label">{html_mod.escape(g["label"])}</span>'
        f'<span class="hero-gate-detail">{html_mod.escape(g["detail"])}</span>'
        f'</div>'
        for g in verdict["evidence"]
    )
    flags = "".join(
        f'<div class="hero-risk">{html_mod.escape(t)}</div>'
        for t in (verdict.get("caveat"), verdict.get("risk")) if t
    ) + (f'<div class="hero-risk note">{html_mod.escape(verdict["note"])}</div>' if verdict.get("note") else "")

    st.markdown(
        f"""\
<div class="hero-card {html_mod.escape(verdict["signal_class"])}">
  <div class="hero-top">
    <div class="hero-signal-block">
      <div class="hero-eyebrow">{html_mod.escape(verdict["eyebrow"])}</div>
      <div class="hero-signal">{html_mod.escape(verdict["signal"])}</div>
    </div>
    <div class="hero-conviction-block">
      <span class="hero-chip" style="background:{chip_style[1]};color:{chip_style[0]};">\
{html_mod.escape(trust["chip"])}</span>
      <div class="hero-conviction" style="color:{tier_color};">{html_mod.escape(action["label"])}</div>
      <div class="hero-conviction-sub">{_glue(html_mod.escape(action["prose"]))}</div>
    </div>
  </div>
  <div class="hero-headline">{html_mod.escape(verdict["headline"])}</div>
  <div class="hero-limit">{html_mod.escape(verdict["limit"])}</div>
  <div class="hero-gates">{rows}</div>
  {flags}
  <div class="hero-foot">{html_mod.escape(verdict["foot"])}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def _fmt_cell(value, precision: int) -> str:
    """Format one cell value for display (NaN → em dash; floats to `precision`).

    Dates render date-only: this is a DAILY system, so a Timestamp's
    ``00:00:00`` time component is noise — never shown.
    """
    if value is None or (isinstance(value, str) and not value.strip()):    # an empty cell says so
        return "—"
    # Date-only for any datetime-like (pd.Timestamp subclasses datetime.date).
    if isinstance(value, (pd.Timestamp, _dt.date)):
        try:
            if pd.isna(value):
                return "—"
        except (TypeError, ValueError):
            pass
        return value.strftime("%Y-%m-%d")
    # Signed figures carry the typographic minus (U+2212), as every family table writes them;
    # a hyphen between digits (a date, a range) is not a sign and stays.
    if isinstance(value, float):
        if value != value:            # NaN
            return "—"
        s = f"{value:,.{precision}f}"
        if not _NONZERO.search(s):                 # rounds to zero: no sign, as it takes no colour
            s = s.lstrip("-")
        return s.replace("-", "\u2212")
    if isinstance(value, (int,)) and not isinstance(value, bool):
        return f"{value:,}".replace("-", "\u2212")
    try:
        if pd.isna(value):
            return "—"
    except (TypeError, ValueError):
        pass
    return _SIGNED.sub("\u2212", html_mod.escape(str(value)))


_SIGNED = _re.compile(r"(?<![\w.])-(?=[₹$€£]?\d)")     # a hyphen-minus that signs a number
_NONZERO = _re.compile(r"[1-9]")                  # a figure with no other digit reads as zero


# A number written as text: optional sign or ≈/±, optional currency, digits with
# separators and decimals, an optional unit (%, ×, σ, pts, pp, L, Cr …), optionally a
# range to a second such number, optionally a parenthetical ("1,625.48 (−14.5%)").
import re as _nre
_NUM = r"[+\-−±≈~]?\s*[₹$]?\s*\d[\d,]*(?:\.\d+)?\s*(?:%|×|x|σ|pts|pp|bps|u|L|Cr|K|M|B)?"
_NUM_TEXT = _nre.compile(rf"^{_NUM}(?:\s*–\s*{_NUM})?(?:\s*\([^)]*\))?$")
_EMPTY_TEXT = {"", "—", "–", "-"}


def _is_numeric_text(s: "pd.Series") -> bool:
    """Is this object column a column of numbers written as text?

    Every non-empty value must read as a number (dashes for missing are allowed),
    and at least one must be present: a column of dashes is not evidence either way.
    """
    if s.dtype != object:
        return False
    seen = False
    for v in s:
        if v is None or (isinstance(v, float) and v != v):
            continue
        if not isinstance(v, str):
            return False
        t = v.strip()
        if t in _EMPTY_TEXT:
            continue
        if not _NUM_TEXT.match(t):
            return False
        seen = True
    return seen


# Column-name tokens that must stay UPPER-CASE when a raw column name is
# prettified into a professional header ("MSF_Osc" → "MSF Osc", not "Msf Osc").
# (Deliberately NOT including "OSC" — an oscillator column reads more
# professionally as "Osc" than "OSC", matching the source design.)
_HEADER_ACRONYMS = {
    "RSI", "MA", "MSF", "MMR", "VAP", "IC", "HR", "HMM", "GARCH", "CUSUM",
    "ADF", "KPSS", "DDM", "OU", "PCA", "US", "FX", "ID", "N", "T", "Z", "R2",
    "OHLC", "OHLCV", "ATR", "MACD", "EMA", "SMA", "AD", "EW", "DMA",
}


def _prettify_header(name: str) -> str:
    """Turn a raw column/field name into a professional table header.

    ``divergence_type`` → ``Divergence Type``; ``MSF_Osc`` → ``MSF Osc``;
    ``Change_Point`` → ``Change Point``; ``val_ic`` → ``Val IC``. Already-clean
    headers ("Buy Avg Δ", "Period") pass through with only per-word acronym
    casing applied.
    """
    raw = str(name).replace("_", " ").strip()
    if not raw:
        return ""
    out = []
    for word in raw.split():
        up = word.upper()
        if up in _HEADER_ACRONYMS:
            out.append(up)
        elif word.isupper() and len(word) <= 4:   # keep short all-caps as-is
            out.append(word)
        elif any(ch.isdigit() for ch in word) and word.isupper():
            out.append(word)
        else:
            out.append(word[:1].upper() + word[1:])
        # Preserve non-alphanumeric tokens verbatim (Δ, %, etc.)
        if not word[:1].isalnum() or "α" <= word[:1] <= "ω":
            out[-1] = word
    return " ".join(out)


def _sort_key(val) -> str:
    """The unrounded value of a cell, for the headings to sort on (`_table_extras`)."""
    return f' data-v="{html_mod.escape(str(val), quote=True)}"'


def _table_extras(t: dict) -> str:
    """What every table can do, added to its frame: headings sort their column in the browser, on the unrounded
    values, and a name in the first column stays in view when the table scrolls sideways.

    A number starts from its largest and a name from A; a second press turns it round and a third gives the table's
    own order back. A dash is always last. A table of fewer than four rows, or one with a rule across it (history
    above today), keeps its order. A first column wider than half the frame does not stay: it would hide the rest.

    Where the table is wider than its frame, on a tablet and a computer, the column that names the row stays in view
    wherever it stands (``data-pin``); a long name or explanation is wrapped, where it had run on one line for up to
    eight screens, and the explanations share the room the figures leave, so that a row is seen whole where it can be;
    and the frame grows with the rows (to ``data-most``). A phone is as before."""
    css = f"""
    th button {{ all:unset; cursor:pointer; }}
    th button:hover, th[aria-sort] button {{ color:{t['ink_primary']}; }}
    th button:focus-visible {{ outline:2px solid {t['accent']}; outline-offset:3px; border-radius:2px; }}
    th[aria-sort=ascending] button::after {{ content:" \u2191"; }}
    th[aria-sort=descending] button::after {{ content:" \u2193"; }}
    @media (pointer:coarse) {{ th button {{ padding:8px 0; margin:-8px 0; }} }}
    .stay td.lbl:first-child {{ position:sticky; left:0; z-index:1; background:{t['surface_a']}; }}
    .stay th.lbl:first-child {{ left:0; z-index:3; }}
    .stay tbody tr:hover td.lbl:first-child {{ background:linear-gradient({t['accent_hover']},{t['accent_hover']}),{t['surface_a']}; }}
    .stay tr.past td.lbl:first-child, .tab tr.past td.pin {{ opacity:1; color:{t['ink_tertiary']}; }}   /* see-through, it had let the row slide under its text */
    .tab td.pin {{ position:sticky; left:0; z-index:1; background:{t['surface_a']}; box-shadow:1px 0 0 {t['border_subtle']}; }}
    .tab th.pin {{ left:0; z-index:3; box-shadow:1px 0 0 {t['border_subtle']}; }}
    .tab tbody tr:hover td.pin {{ background:linear-gradient({t['accent_hover']},{t['accent_hover']}),{t['surface_a']}; }}
    .tab td.wrap {{ white-space:normal; overflow-wrap:anywhere; }}
    .tab.tall td {{ vertical-align:top; }}"""
    js = """(function () {
      const box = document.querySelector('.tt-scroll'), body = document.querySelector('tbody'), heads = [...document.querySelectorAll('thead th')];
      if (!box || !body) return;
      const fit = () => { const c = body.querySelector('td.lbl:first-child'); box.classList.toggle('stay', !!c && c.offsetWidth < box.clientWidth / 2); };
      // the frame, and the box around it that the page sizes for it
      const held = (frame, h) => { if (!frame) return; frame.style.height = h;
        const own = frame.closest('[data-testid=stElementContainer]'); if (own) own.style.height = h && 'auto'; };
      const tablet = () => {
        const cells = i => [heads[i], ...[...body.rows].filter(r => r.cells.length === heads.length).map(r => r.cells[i])];
        let screen = window.innerWidth, frame = null;
        try { screen = window.parent.innerWidth; frame = window.frameElement; } catch (e) { /* on its own: the frame is the screen */ }
        box.classList.remove('tab', 'tall'); box.style.maxHeight = ''; held(frame, '');
        box.querySelectorAll('.pin, .wrap').forEach(c => { c.classList.remove('pin', 'wrap'); c.style.minWidth = ''; });
        const wide = box.clientWidth, pin = Number(box.dataset.pin);
        if (screen < 761 || box.scrollWidth <= wide + 1 || !heads[pin]) return false;
        const long = heads.map(h => h.offsetWidth), wrap = (i, w) => cells(i).forEach((c, n) => { if (n) c.classList.add('wrap'); c.style.minWidth = w + 'px'; });
        box.classList.remove('stay'); box.classList.add('tab'); cells(pin).forEach(c => c.classList.add('pin'));
        const name = Math.min(long[pin], Math.max(170, Math.round(wide * 0.32)));
        if (long[pin] > name) wrap(pin, name);
        const text = heads.map((h, i) => i).filter(i => i !== pin && !heads[i].classList.contains('num') && long[i] > 340);
        // on a desk the sentences share the room the figures leave, so that the row is seen whole where it can be
        const rest = wide - long.reduce((n, w, i) => n + (i === pin ? name : text.includes(i) ? 0 : w), 0) - 2;
        const share = Math.floor(rest / (text.length || 1)), desk = screen > 1359;
        // a column that starts at or past the frame's edge runs wide too: wrapped, it made a row tall for a sentence nobody could see
        const off = i => long.slice(0, i).reduce((a, b) => a + b, 0) > wide - 260;
        // where they do not all fit, the first is kept narrow beside the row and the others, off the frame, run wide: narrow, they made every row in sight tall
        text.forEach((i, n) => { wrap(i, Math.min(long[i], desk && share >= 220 ? share : off(i) ? 640 : !desk ? Math.max(260, Math.min(440, wide - name - 16)) : n ? 640 : 260)); box.classList.add('tall'); });
        const tall = document.querySelector('table').offsetHeight, most = Number(box.dataset.most), h = tall <= most + 66 ? tall : most;
        if (h > box.clientHeight + 1) { box.style.maxHeight = h + 'px'; held(frame, h + 'px'); }
        return true;
      };
      let was = 0;
      const lay = again => { if (again !== true && was === window.innerWidth) return; was = window.innerWidth; if (!tablet()) fit(); };
      lay(true); window.addEventListener('resize', lay); if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => lay(true));
      const own = [...body.rows];
      if (own.length < 4 || own.some(r => r.cells.length !== heads.length)) return;
      const raw = (r, i) => { const c = r.cells[i], v = c.dataset.v; return v === undefined ? c.textContent.trim() : v; };
      const gone = v => /^(|\u2014|nan|none|nat|<na>)$/i.test(v.trim());
      const unit = { k: 1e3, l: 1e5, lakh: 1e5, m: 1e6, cr: 1e7, crore: 1e7, b: 1e9 };
      const number = v => { const x = Number(v); if (!Number.isNaN(x)) return x;
        const m = v.replace(/\u2212/g, '-').replace(/[\u20b9$,+\\s]/g, '').match(/^-?\\d*\\.?\\d+/); if (!m) return NaN;
        const u = v.trim().match(/\\d\\s*([a-z]+)$/i); return parseFloat(m[0]) * (u && unit[u[1].toLowerCase()] || 1); };
      const date = v => /^\\d{1,2} [A-Z][a-z]{2} \\d{4}|^\\d{4}-\\d\\d-\\d\\d/.test(v) ? Date.parse(v) : NaN;
      heads.forEach((th, i) => {
        if (!th.textContent.trim()) return;
        const b = document.createElement('button'); b.type = 'button'; b.append(...th.childNodes); th.append(b);
        b.onclick = () => {
          const vals = own.map(r => raw(r, i)), some = vals.filter(v => !gone(v)), isNum = th.classList.contains('num');
          const read = some.length && some.every(v => !Number.isNaN(date(v))) ? date : isNum && some.every(v => !Number.isNaN(number(v))) ? number : null;
          const first = read === number ? 'descending' : 'ascending', now = th.getAttribute('aria-sort');
          const next = !now ? first : now === first ? (first === 'ascending' ? 'descending' : 'ascending') : null;
          heads.forEach(h => h.removeAttribute('aria-sort'));
          if (!next) { own.forEach(r => body.append(r)); return; }
          th.setAttribute('aria-sort', next); const up = next === 'ascending' ? 1 : -1;
          [...own].sort((x, y) => { const a = raw(x, i), c = raw(y, i); if (gone(a) || gone(c)) return gone(a) - gone(c);
            return (read ? read(a) - read(c) : a.localeCompare(c, undefined, { numeric: true })) * up; }).forEach(r => body.append(r));
        };
      });
    })();"""
    return f"<style>{css}</style><script>{js}</script>"


def render_data_table(
    df: "pd.DataFrame",
    *,
    index_label: str | None = None,
    show_index: bool | None = None,
    max_rows: int | None = None,
    precision: int = 2,
    col_precision: dict[str, int] | None = None,
    sign_color_cols: "set[str] | None" = None,
    label_col: str | None = None,
    col_labels: dict[str, str] | None = None,
    max_height: int = 520,
    row_height: int = 30,
) -> None:
    """Render a DataFrame as the app's one institutional table.

    The only table primitive in this app — there is no bare ``st.dataframe``
    anywhere, because Streamlit's grid brings its own typeface, row height,
    header treatment and hover, none of which can be reached from the app's
    stylesheet. Sticky muted header, hairline row rules, right-aligned tabular
    numerics, a bolder "label" column, and horizontal/vertical scroll under a
    fixed ``max_height`` — safe on both the 10-row divergence table and the
    full dataset viewer.

    Rows are 27px (was 42): the old height came from 0.6rem cell padding at a
    0.75rem font, which is a comfortable READING density, not a scanning one.
    A table a trader scans should fit twice as many rows in the same panel.

    Wrap it in ``render_table_panel`` rather than calling it directly, so the
    table gets the same header anatomy as every chart.

    Parameters
    ----------
    index_label : shown as the first column header when the index is rendered;
        also forces the index to render.
    show_index : override index rendering (default: auto — shown when the index
        is not a plain 0..N RangeIndex, i.e. it carries dates/labels).
    max_rows : cap to the LAST ``max_rows`` rows (tables are newest-relevant).
    precision / col_precision : default and per-column float precision.
    sign_color_cols : numeric columns whose values are tinted emerald/rose by
        sign (the "signal" colouring from Pragyam's per-signal columns).
    label_col : the column to style as the bold Space-Grotesk label (default:
        the index if shown, else the first column).
    col_labels : explicit header overrides ``{raw_name: display}``; any column
        not listed is auto-prettified (``MSF_Osc`` → ``MSF Osc``).
    """
    if df is None or getattr(df, "empty", True):
        st.markdown('<div class="panel-state">No rows to display.</div>',
                    unsafe_allow_html=True)
        return

    view = df.tail(max_rows).copy() if max_rows else df.copy()
    if isinstance(view.columns, pd.MultiIndex):
        view.columns = [" · ".join(str(x) for x in c) for c in view.columns]

    if show_index is None:
        show_index = index_label is not None or not isinstance(view.index, pd.RangeIndex)
    idx_header = (index_label or _prettify_header(view.index.name or "")) if show_index else ""
    col_labels = col_labels or {}

    def _header(c: str) -> str:
        return col_labels.get(c) or _prettify_header(c)

    cols = list(view.columns)
    numeric_cols = {c for c in cols if pd.api.types.is_numeric_dtype(view[c])}
    # A column of numbers already formatted as text ("1,901.70", "+₹25,575", "+3.4%",
    # "1,625.48 (−14.5%)", "325 (1 lot)") is still a column of numbers: right-aligned in
    # the primary ink. Read by dtype alone it was text — left-aligned and tertiary, so a
    # table of prices and P&L read as prose. The label column is never a numeric column.
    _lbl = label_col if label_col is not None else ("__index__" if show_index else (cols[0] if cols else None))
    text_numeric = {c for c in cols if c not in numeric_cols and c != _lbl and _is_numeric_text(view[c])}
    numeric_cols |= text_numeric
    sign_cols = (sign_color_cols or set()) & numeric_cols
    col_precision = col_precision or {}
    # The label column: explicit, else the index (when shown), else first column.
    if label_col is None:
        label_col = "__index__" if show_index else (cols[0] if cols else None)

    t = _table_tokens()

    def _header_cells() -> str:
        cells = []
        if show_index:
            cells.append(f'<th class="lbl">{html_mod.escape(str(idx_header))}</th>')
        for c in cols:
            cls = "num" if c in numeric_cols and c != label_col else "lbl" if c == label_col else "txt"
            cells.append(f'<th class="{cls}">{_own_case(html_mod.escape(_header(c)))}</th>')
        return "".join(cells)

    def _value_html(c: str, val) -> str:
        p = col_precision.get(c, precision)
        text = _fmt_cell(val, p)
        if c in sign_cols and text != "—" and not _NONZERO.search(text):
            # Zero on screen is zero: no sign and no colour, whatever the unrounded value was
            # (+0.004 shown as 0.00 took the gain colour, a row of "zeros" read as a split).
            shown = text[1:] if text[:1] in "+-\u2212" else text
            return f'<span style="color:{t["ink_tertiary"]};font-weight:600;">{shown}</span>'
        if c in sign_cols and c in text_numeric and text != "—":
            # A formatted number carries its sign as its first character.
            s = str(val).strip()[:1]
            sgn = 1 if s == "+" else -1 if s in ("−", "-") else 0
            color = t["emerald"] if sgn > 0 else t["rose"] if sgn < 0 else t["ink_tertiary"]
            return f'<span style="color:{color};font-weight:600;">{text}</span>'
        if c in sign_cols and text != "—":
            try:
                fv = float(val)
                color = (t["emerald"] if fv > 1e-12 else t["rose"] if fv < -1e-12
                         else t["ink_tertiary"])
                return f'<span style="color:{color};font-weight:600;">{text}</span>'
            except (TypeError, ValueError):
                pass
        return text

    body_rows = []
    for idx, row in view.iterrows():
        tds = []
        if show_index:
            tds.append(f'<td class="lbl">{_fmt_cell(idx, precision)}</td>')
        for c in cols:
            cls = "num" if c in numeric_cols and c != label_col else "lbl" if c == label_col else "txt"
            tds.append(f'<td class="{cls}"{_sort_key(row[c])}>{_value_html(c, row[c])}</td>')
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    # ── Height arithmetic ────────────────────────────────────────────────
    # The iframe is a fixed pixel box; anything the table needs beyond it is
    # CUT, not scrolled, because `scrolling=False` hands the scroll to the
    # inner div. So the number below has to be exactly right, and it was not:
    # `row_height=27` was a guess against CSS that actually renders
    # 0.4rem x 2 padding + 11px/1.5 text + a 1px rule = 30.3px per row. Every
    # table in the app was therefore short by ~3px per row — half a row on a
    # five-row table, a whole row on a fifteen-row one, which is exactly the
    # clipped last line visible on every table surface.
    #
    # The fix is to stop guessing: the padding, line box and rule below are
    # written into the CSS from these same constants, so the height is true by
    # construction rather than by two numbers happening to agree.
    _PAD_Y, _LINE_H, _RULE = 6, 20, 1               # body cell
    _HPAD_Y, _HLINE_H = 8, 16                       # header cell
    _TOP_PAD = 0                                    # .tt-scroll padding-top
    row_h = max(row_height, _PAD_Y * 2 + _LINE_H + _RULE)
    header_h = _HPAD_Y * 2 + _HLINE_H + _RULE
    n_rows = len(view)
    # +2 as a rounding guard. Sub-pixel layout can leave a fractional pixel
    # unaccounted for, and the two failure modes are not symmetric: two pixels
    # of slack is invisible, two pixels short cuts a row of data in half.
    content_h = _TOP_PAD + header_h + n_rows * row_h + 2
    # A longer table stops half-way down a row, so it is plain there are more; one or two rows over, it is shown whole.
    iframe_h = content_h if content_h <= max_height + 2 * row_h else int(header_h + (max(1, round((max_height - header_h) / row_h)) - 0.5) * row_h)
    _pin = (["__index__"] * bool(show_index) + cols).index(label_col) if label_col in cols or label_col == "__index__" else 0     # the column that names the row
    _pad_x = "0.5rem" if len(cols) + bool(show_index) > 10 else "0.75rem"     # many columns: a desk shows them all

    # The iframe cannot see the app's stylesheet, so the design tokens it needs
    # are restated here as literals (see _TABLE_TOKENS_*). Values below mirror
    # theme.css exactly: --fs-2xs header, --fs-xs body, s2/s3 cell padding,
    # hairline rules. Nothing here is a one-off number.
    table_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    @import url('{_TABLE_FONTS}');
    {_TABLE_SIGNS}
    * {{ margin:0; padding:0; box-sizing:border-box; }}
    html {{ -webkit-text-size-adjust:100%; text-size-adjust:100%; }}   /* iOS keeps the type scale as written (theme.css: "Text keeps its size on a phone") */
    /* JetBrains Mono — the app's data face, and the one _TABLE_FONTS actually
       imports. This said 'IBM Plex Mono' while importing JetBrains, so the
       declared family was never loaded and every table in the app fell through
       to the system default (Menlo/Courier). Tables were the one surface
       rendering in a typeface the rest of the UI does not use. */
    body {{ font-family:'JetBrains Mono',Inter,ui-monospace,SFMono-Regular,Menlo,monospace;
            background:transparent; color:{t['ink_primary']};
            font-variant-numeric:tabular-nums; font-feature-settings:"tnum" 1,"zero" 1; }}
    /* A hair of top padding so the sticky header cannot sit flush against
       the panel header rendered directly above this iframe — the two read as
       one doubled, overlapping header row without it. */
    html, body {{ height:100%; }}
    /* 100%, not a literal: the scroller has to fill the iframe EXACTLY. Any
       residual rounding in the height arithmetic above then shows up as a
       scrollbar, which is recoverable, instead of as a row cut off at the
       iframe's bottom edge, which is not. */
    .tt-scroll {{ padding-top:{_TOP_PAD}px; max-height:100%; overflow:auto;
                  scrollbar-width:thin; scrollbar-color:{t['ink_tertiary']} transparent; }}
    .tt-scroll::-webkit-scrollbar {{ width:9px; height:9px; }}
    .tt-scroll::-webkit-scrollbar-track {{ background:transparent; }}
    .tt-scroll::-webkit-scrollbar-thumb {{ background:{t['border']}; border-radius:100px; }}
    .tt-scroll::-webkit-scrollbar-thumb:hover {{ background:{t['ink_tertiary']}; }}
    .tt-scroll::-webkit-scrollbar-corner {{ background:transparent; }}
    table {{ width:100%; border-collapse:collapse; }}
    /* Header: muted, uppercase, hairline rule. It was a 2px accent-coloured
       rule with an accent-coloured first cell — the heaviest horizontal line
       in the app, sitting under its quietest content. A header is a label for
       a column, not a claim about it. */
    thead th {{ position:sticky; top:0; z-index:2;
        background:{t['header_a']};
        color:{t['ink_tertiary']}; font-size:0.75rem; font-weight:600;
        text-transform:uppercase; letter-spacing:0.06em;
        padding:{_HPAD_Y}px {_pad_x}; line-height:{_HLINE_H}px;
        border-bottom:{_RULE}px solid {t['border']}; text-align:left; white-space:nowrap; }}
    thead th.num {{ text-align:right; }}
    /* Row separation is a hairline OR a tint, never both — the two together
       are what made this read as a spreadsheet export. */
    tbody tr {{ border-bottom:{_RULE}px solid {t['border_subtle']};
                transition:background 120ms cubic-bezier(0.2,0,0,1); }}
    tbody tr:hover {{ background:{t['accent_hover']}; }}
    tbody td {{ padding:{_PAD_Y}px {_pad_x}; color:{t['ink_primary']}; font-size:0.875rem;
                line-height:{_LINE_H}px; vertical-align:middle; white-space:nowrap; }}
    tbody td.num {{ text-align:right; }}
    tbody td.lbl {{ font-weight:600; color:{t['ink_primary']}; }}
    tbody td.txt {{ color:{t['ink_tertiary']}; }}
    </style></head><body>
    <div class="tt-scroll" data-pin="{_pin}" data-most="{iframe_h if iframe_h < content_h else max(iframe_h, max_height)}"><table>
    <thead><tr>{_header_cells()}</tr></thead>
    <tbody>{''.join(body_rows)}</tbody>
    </table></div>{_table_extras(t)}</body></html>"""

    # Exactly the table's height: the 8px once added for an inset under the panel's header went with the inset.
    _components_html(table_html, height=iframe_h, scrolling=False)


def render_warning_box(title: str, content: str) -> None:
    """Render a themed alert/warning box."""
    st.markdown(
        f"""
        <div class="warning-box">
            <div class="icon"></div>
            <div>
                <div class="title">{html_mod.escape(title)}</div>
                <div class="content">{_glue(html_mod.escape(content))}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
