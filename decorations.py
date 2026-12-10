# Small reusable decorations for the app: a blueprint-style grid and little flowers.
# Each function returns an HTML/SVG string, so the same piece can be placed anywhere with st.markdown.
# Colours are see-through greys or the 4 class colours, so everything works in light and dark mode.

# Soft versions of the 4 class colours (coral, amber, mint, violet) for the flower petals
PETALS = ["#ff5c6c", "#ffc43d", "#2dd4a3", "#a78bfa"]

GRID = "rgba(128,140,150,0.14)"      # blueprint grid lines
MARK = "rgba(128,140,150,0.75)"      # blueprint crop marks

CSS = f"""
/* Blueprint: faint square grid with crop marks in the 4 corners */
.blueprint {{
  position: relative; border: 1px solid rgba(128,140,150,0.25); border-radius: 0.6rem;
  background:
    linear-gradient({MARK},{MARK}) top 8px left 8px / 14px 1.5px no-repeat,
    linear-gradient({MARK},{MARK}) top 8px left 8px / 1.5px 14px no-repeat,
    linear-gradient({MARK},{MARK}) top 8px right 8px / 14px 1.5px no-repeat,
    linear-gradient({MARK},{MARK}) top 8px right 8px / 1.5px 14px no-repeat,
    linear-gradient({MARK},{MARK}) bottom 8px left 8px / 14px 1.5px no-repeat,
    linear-gradient({MARK},{MARK}) bottom 8px left 8px / 1.5px 14px no-repeat,
    linear-gradient({MARK},{MARK}) bottom 8px right 8px / 14px 1.5px no-repeat,
    linear-gradient({MARK},{MARK}) bottom 8px right 8px / 1.5px 14px no-repeat,
    linear-gradient({GRID} 1px, transparent 1px) 0 0 / 18px 18px,
    linear-gradient(90deg, {GRID} 1px, transparent 1px) 0 0 / 18px 18px;
}}
/* The same blueprint look on a Streamlit container made with st.container(key="drawing") */
.st-key-drawing {{
  padding: 1.1rem 1.2rem 0.6rem 1.2rem; border: 1px solid rgba(128,140,150,0.25); border-radius: 0.6rem;
  background:
    linear-gradient({MARK},{MARK}) top 8px left 8px / 14px 1.5px no-repeat,
    linear-gradient({MARK},{MARK}) top 8px left 8px / 1.5px 14px no-repeat,
    linear-gradient({MARK},{MARK}) bottom 8px right 8px / 14px 1.5px no-repeat,
    linear-gradient({MARK},{MARK}) bottom 8px right 8px / 1.5px 14px no-repeat,
    linear-gradient({GRID} 1px, transparent 1px) 0 0 / 18px 18px,
    linear-gradient(90deg, {GRID} 1px, transparent 1px) 0 0 / 18px 18px;
}}
.dimension {{ position: absolute; right: 1.4rem; bottom: 0.7rem; font-family: 'IBM Plex Mono', monospace;
              font-size: 0.7rem; opacity: 0.55; display: flex; align-items: center; gap: 0.4rem; }}
.dimension::before, .dimension::after {{ content: ""; width: 2.2rem; height: 1px; background: currentColor; }}

/* Flowers: sway gently; stay still for visitors who ask their computer for less motion */
.flower {{ display: inline-block; vertical-align: middle; transform-origin: 50% 90%;
           animation: sway 4s ease-in-out infinite; }}
.flower.slow {{ animation-duration: 5.5s; animation-delay: -1.5s; }}
@keyframes sway {{ 0%, 100% {{ transform: rotate(-5deg); }} 50% {{ transform: rotate(5deg); }} }}
@media (prefers-reduced-motion: reduce) {{ .flower {{ animation: none; }} }}
.bouquet {{ position: absolute; right: 1.4rem; top: 1rem; display: flex; align-items: flex-end; gap: 0.1rem;
            pointer-events: none; }}
.footer {{ margin: 2.4rem 0 0.4rem 0; text-align: center; font-size: 0.8rem; opacity: 0.7; }}
.footer .row {{ display: flex; justify-content: center; gap: 0.5rem; margin-bottom: 0.4rem; }}
@media (max-width: 640px) {{ .bouquet, .dimension {{ display: none; }} }}
"""


def flower(color, size=18, stem=False, slow=False):
    # One flower: 5 rounded petals around a yellow centre, optionally on a short stem
    petals = ""
    for angle in [0, 72, 144, 216, 288]:
        petals += (f"<ellipse cx='12' cy='6.5' rx='3.6' ry='5.5' fill='{color}' fill-opacity='0.6' "
                   f"transform='rotate({angle} 12 12)'/>")
    stem_part = ""
    height = 24
    if stem:
        height = 40
        stem_part = ("<path d='M12 18 Q10 28 12 39' stroke='#2dd4a3' stroke-width='1.4' fill='none' opacity='0.7'/>"
                     "<ellipse cx='8.5' cy='29' rx='3.4' ry='1.6' fill='#2dd4a3' fill-opacity='0.55' "
                     "transform='rotate(-30 8.5 29)'/>")
    css_class = "flower slow" if slow else "flower"
    scale = size / 24
    return (f"<svg class='{css_class}' width='{24 * scale:.0f}' height='{height * scale:.0f}' "
            f"viewBox='0 0 24 {height}' aria-hidden='true'>{stem_part}{petals}"
            f"<circle cx='12' cy='12' r='3' fill='#ffc43d'/></svg>")


def bouquet():
    # Three flowers on stems, for the right side of a header
    return ("<div class='bouquet'>"
            + flower(PETALS[0], 34, stem=True)
            + flower(PETALS[3], 26, stem=True, slow=True)
            + flower(PETALS[2], 30, stem=True)
            + "</div>")


def dimension(text):
    # A technical-drawing size label: |—— 800 × 128 px ——|
    return f"<div class='dimension'>{text}</div>"


def footer(text):
    # A row of four small flowers (one per class colour) above a line of text
    row = "".join(flower(color, 14, slow=(i % 2 == 1)) for i, color in enumerate(PETALS))
    return f"<div class='footer'><div class='row'>{row}</div>{text}</div>"
