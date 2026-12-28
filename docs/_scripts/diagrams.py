"""
Draw the two diagrams in the docs (one shared style):

    python docs/_scripts/diagrams.py

* ``_static/arborist_workflow.svg``: how a run fits together;
* ``_static/evolution_step.svg``: inside one evolution step (matches the
  numbered list under "One step" on the Evolving a tree page).
"""
import os
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "..", "_static")

KIND = {  # fill, stroke
    "config": ("#eef3fb", "#3b6db3"),
    "run": ("#fdf1e4", "#c26a12"),
    "tree": ("#ebf5ee", "#2e8a4f"),
    "out": ("#f3effa", "#7b5ea7"),
    "plain": ("#f4f4f4", "#8a8a8a"),
}
CSS = """
  .ttl { font-size: 24px; font-weight: 700; fill: #1d1d1d; }
  .sub { font-size: 13px; fill: #666; font-style: italic; }
  .col { font-size: 15px; font-weight: 700; fill: #8a8a8a; letter-spacing: 2px; }
  .h { font-size: 17px; font-weight: 700; fill: #1d1d1d; }
  .t { font-size: 14px; fill: #333; }
  .c { font-size: 13.5px; fill: #1d1d1d; font-family: Menlo, Consolas, monospace; }
  .s { font-size: 12.5px; fill: #666; font-style: italic; }
  .n { font-size: 13px; font-weight: 700; fill: #fff; }
  .ln { stroke: #4a4a4a; stroke-width: 1.6; fill: none; marker-end: url(#a); }
  .dash { stroke: #8a8a8a; stroke-width: 1.4; fill: none; stroke-dasharray: 5 4; marker-end: url(#a); }
"""
LINE = {"h": 24, "t": 21, "c": 21, "s": 19}


class SVG:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, s, cls="t", anchor="start"):
        self.add(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{escape(s)}</text>')

    def column(self, x, y, w, h, label):
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#fafafa" '
                 f'stroke="#cfcfcf" stroke-width="1.3" stroke-dasharray="6 5"/>')
        self.text(x + w / 2, y + 30, label, "col", "middle")

    def box(self, x, y, w, kind, lines, h=None, badge=None):
        """lines: list of (cls, text). Returns (x, y, w, h)."""
        fill, stroke = KIND[kind]
        if h is None:
            h = 18 + sum(LINE[c] for c, _ in lines) + 10
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="1.8"/>')
        yy = y + 8
        pad = 16
        if badge is not None:
            self.add(f'<circle cx="{x + 22}" cy="{y + 24}" r="12" fill="{stroke}"/>')
            self.text(x + 22, y + 29, str(badge), "n", "middle")
            pad = 42
        for i, (cls, s) in enumerate(lines):
            yy += LINE[cls]
            self.text(x + (pad if i == 0 or badge is None else 16), yy - 4, s, cls)
        return (x, y, w, h)

    def arrow(self, pts, cls="ln"):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.add(f'<path d="{d}" class="{cls}"/>')

    def save(self, path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'font-family="Helvetica, Arial, sans-serif">\n<defs><marker id="a" '
                'viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#4a4a4a"/></marker>'
                f'<style>{CSS}</style></defs>\n<rect width="{self.w}" height="{self.h}" fill="#fff"/>\n')
        with open(path, "w") as f:
            f.write(head + "\n".join(self.items) + "\n</svg>\n")
        print("wrote", path)


def bottom(b):
    x, y, w, h = b
    return (x + w / 2, y + h)


def top(b):
    x, y, w, h = b
    return (x + w / 2, y)


def workflow():
    W, H = 1400, 880
    s = SVG(W, H)
    s.text(W / 2, 42, "How an Arborist run fits together", "ttl", "middle")
    s.text(W / 2, 66, "configure → grow → evolve → save and analyze; one tree per call, "
           "many trees with Forest (one tree per core)", "sub", "middle")
    cw, gap, x0, y0, ch = 320, 24, 26, 92, 770
    xs = [x0 + i * (cw + gap) for i in range(4)]
    for x, lab in zip(xs, ["1 · CONFIGURE", "2 · GROW", "3 · EVOLVE", "4 · SAVE & ANALYZE"]):
        s.column(x, y0, cw, ch, lab)
    bw = cw - 40

    # 1 configure
    x = xs[0] + 20
    c1 = s.box(x, 150, bw, "config", [("h", "Cosmology"), ("c", "build_cosmology(h, Om0, ...)"),
                                      ("s", "a Colossus cosmology")])
    c2 = s.box(x, c1[1] + c1[3] + 18, bw, "config", [("h", "ResolutionConfig"),
               ("t", "leaf mass · disruption mass"), ("s", "absolute masses, Msun/h")])
    c3 = s.box(x, c2[1] + c2[3] + 18, bw, "config", [("h", "ParkinsonParams"),
               ("t", "G0, γ1, γ2, γ3"), ("s", "Benson+21 calibration (default)")])
    c4 = s.box(x, c3[1] + c3[3] + 18, bw, "config", [("h", "ConcentrationConfig"),
               ("t", "Zhao+09 (default), Correa+15,"), ("t", "Ludlow+16")])
    c5 = s.box(x, c4[1] + c4[3] + 18, bw, "config", [("h", "PhysicsConfig"),
               ("t", "β_DF (friction) · A_tidal / α"), ("t", "merging · Coulomb-log floor"),
               ("t", "release on host termination"), ("s", "every field is saved with the tree")])

    # 2 grow
    x = xs[1] + 20
    g1 = s.box(x, 150, bw, "run", [("c", "grow_tree(...)"), ("t", "Parkinson+08 merger tree"),
               ("t", "concentrations of every halo"), ("t", "Li+20 orbits at infall"),
               ("s", "arborist.grow")])
    g2 = s.box(x, g1[1] + g1[3] + 40, bw, "tree", [("h", "Tree (unevolved)"),
               ("t", "Host: mass history, NFW"), ("t", "Subhalos: accretion mass, z,"),
               ("t", "concentration, orbit"), ("t", "masses are inclusive"),
               ("s", "seed recorded → tree.regrow()")])
    g3 = s.box(x, g2[1] + g2[3] + 60, bw, "run", [("c", "Forest.grow(n, ncpus)"),
               ("t", "many trees of one host mass,"), ("t", "seeds base + i"), ("s", "arborist.forest")])
    s.arrow([bottom(g1), top(g2)])
    s.arrow([top(g3), bottom(g2)], "dash")
    for b in (c1, c2, c3, c4):
        s.arrow([(b[0] + b[2], b[1] + b[3] / 2), (g1[0] - 4, g1[1] + 30 + 8 * [c1, c2, c3, c4].index(b))])

    # 3 evolve
    x = xs[2] + 20
    e1 = s.box(x, 150, bw, "run", [("c", "tree.evolve(physics)"), ("s", "arborist.evolve.evolve_tree")])
    e2 = s.box(x, e1[1] + e1[3] + 30, bw, "run", [("h", "for each time step:"),
               ("t", "split subhalos into rounds"), ("s", "(each round's hosts already done)"),
               ("h", "for each round:"), ("t", "  1  accretion"), ("t", "  2  profile update"),
               ("t", "  3  tidal stripping (King62)"), ("t", "  4  orbit (DOPRI5 + friction)"),
               ("t", "  5  release to grandparent"), ("t", "  6  record · merge · AD flag"),
               ("s", "see \"One step\" in Evolving a tree")])
    e3 = s.box(x, e2[1] + e2[3] + 30, bw, "tree", [("h", "Tree (evolved)"),
               ("t", "per-subhalo histories: mass,"), ("t", "position, velocity, r_max, V_max"),
               ("s", "surviving / disrupted / merged")])
    s.arrow([bottom(e1), top(e2)])
    s.arrow([bottom(e2), top(e3)])
    e4 = s.box(x, e3[1] + e3[3] + 50, bw, "run", [("c", "forest.evolve(physics, ncpus)"),
               ("t", "every tree of the forest,"), ("t", "one tree per core; seeds base + i"),
               ("s", "arborist.forest")])
    s.arrow([top(e4), bottom(e3)], "dash")
    yf = max(g3[1] + g3[3] / 2, e4[1] + 30)
    s.arrow([(g3[0] + g3[2], g3[1] + g3[3] / 2), (xs[2] + 4, g3[1] + g3[3] / 2), (xs[2] + 4, yf),
             (e4[0] - 2, yf)], "dash")
    s.arrow([(g2[0] + g2[2], g2[1] + 40), (xs[2] + 4, g2[1] + 40), (xs[2] + 4, e1[1] + 30),
             (e1[0] - 2, e1[1] + 30)])
    yp = c5[1] + c5[3] - 20
    s.arrow([(c5[0] + c5[2], yp), (xs[1] + cw + 12, yp), (xs[1] + cw + 12, e1[1] + 48),
             (e1[0] - 2, e1[1] + 48)])

    # 4 save & analyze
    x = xs[3] + 20
    o1 = s.box(x, 150, bw, "out", [("h", "Rings file"), ("c", "tree.save(\"t.h5\")"),
               ("c", "Tree.load(\"t.h5\")"), ("t", "the whole tree, every history,"),
               ("t", "every setting and seed"), ("s", "arborist.io.rings")])
    o2 = s.box(x, o1[1] + o1[3] + 26, bw, "out", [("h", "Canopy"), ("c", "tree.canopy(z=...)"),
               ("t", "one snapshot as columns;"), ("t", "its own small file"), ("s", "arborist.io.canopy")])
    o3 = s.box(x, o2[1] + o2[3] + 26, bw, "out", [("h", "Plots and movies"),
               ("c", "arborist.visualization"), ("t", "trees, histories, mass functions,"),
               ("t", "orbits, maps, movies")])
    o4 = s.box(x, o3[1] + o3[3] + 26, bw, "out", [("h", "Your analysis"),
               ("t", "histories and columns are"), ("t", "NumPy arrays")])
    s.arrow([(e3[0] + e3[2], e3[1] + 30), (xs[3] + 4, e3[1] + 30), (xs[3] + 4, o1[1] + 40),
             (o1[0] - 2, o1[1] + 40)])
    for a, b in ((o1, o2), (o2, o3), (o3, o4)):
        s.arrow([bottom(a), top(b)])
    s.save(os.path.join(STATIC, "arborist_workflow.svg"))


def evolution_step():
    W, H = 1400, 640
    s = SVG(W, H)
    s.text(W / 2, 42, "Inside one evolution step, from z_i to z_i−1", "ttl", "middle")
    s.text(W / 2, 66, "every host potential is frozen for the step, so a subhalo depends only on "
           "its own host: subhalos are stepped in rounds, parents before children", "sub", "middle")
    s.column(26, 92, 380, 520, "ROUNDS")
    s.column(430, 92, 944, 520, "EACH ROUND: THE SIX STEPS")

    # rounds hierarchy
    green, blue = KIND["tree"][1], KIND["config"][1]
    cx = 120
    s.add(f'<circle cx="{cx}" cy="180" r="24" fill="{green}"/>')
    s.text(cx, 185, "host", "n", "middle")
    lvl = [(250, [70, 120, 170], 13, blue), (330, [55, 90, 150, 185], 10, "#7ea4d9"),
           (400, [80, 160], 8, "#bcd0ee")]
    links = [[(cx, 204, x) for x in lvl[0][1]],
             [(70, 263, 55), (70, 263, 90), (170, 263, 150), (170, 263, 185)],
             [(90, 340, 80), (150, 340, 160)]]
    for (yc, xs_, r, col), lk in zip(lvl, links):
        for (x1, y1, x2) in lk:
            s.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{yc - r}" stroke="#9a9a9a" stroke-width="1.3"/>')
        for xx in xs_:
            s.add(f'<circle cx="{xx}" cy="{yc}" r="{r}" fill="{col}"/>')
    s.text(215, 255, "round 1: orbit the host", "t")
    s.text(215, 335, "round 2: orbit round-1", "t")
    s.text(215, 354, "subhalos", "t")
    s.text(215, 405, "round 3: …", "t")
    for i, line in enumerate(["The steps on the right run once per", "round. A subhalo whose host is",
                              "disrupted or merges is moved to its", "own host before its round."]):
        s.text(46, 470 + 20 * i, line, "s")

    # six steps, two rows of three, numbered as in the text
    bw, bh = 280, 132
    xs = [460, 760, 1060]
    ys = [130, 330]
    steps = [
        ("plain", ["Accretion", "new subhalos get a Green", "profile and an orbit in", "their parent's potential"]),
        ("plain", ["Profile update", "last step's bound mass", "is applied to the profile"]),
        ("run", ["Tidal stripping", "King62 tidal radius l_t (all", "of the round at once), then",
                 "m → m − α[m − m(<l_t)] Δt/t_dyn"]),
        ("plain", ["Record", "append to the histories;", "check merging and the", "artificial-disruption flag"]),
        ("plain", ["Release", "outside its parent's tidal", "radius: released to the", "grandparent with P = α Δt/t_dyn"]),
        ("run", ["Orbit", "gravity + Chandrasekhar", "friction, DOPRI5 per orbit,", "the whole round in one call"]),
    ]
    pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[2], ys[0]), (xs[0], ys[1]), (xs[1], ys[1]), (xs[2], ys[1])]
    num = [1, 2, 3, 6, 5, 4]
    boxes = []
    for (kind, lines), (x, y), n in zip(steps, pos, num):
        boxes.append(s.box(x, y, bw, kind, [("h", lines[0])] + [("t", l) for l in lines[1:]],
                           h=bh, badge=n))
    b1, b2, b3, b6, b5, b4 = boxes
    mid = lambda b: b[1] + b[3] / 2  # noqa: E731
    s.arrow([(b1[0] + bw, mid(b1)), (b2[0] - 2, mid(b2))])
    s.arrow([(b2[0] + bw, mid(b2)), (b3[0] - 2, mid(b3))])
    s.arrow([bottom(b3), (b4[0] + bw / 2, b4[1] - 2)])
    s.arrow([(b4[0], mid(b4)), (b5[0] + bw + 2, mid(b5))])
    s.arrow([(b5[0], mid(b5)), (b6[0] + bw + 2, mid(b6))])
    s.arrow([(b6[0] + bw / 2, b6[1] + bh), (b6[0] + bw / 2, b6[1] + bh + 30),
             (b6[0] - 16, b6[1] + bh + 30), (b6[0] - 16, b1[1] + 40), (b1[0] - 2, b1[1] + 40)])
    s.text(b6[0] + 6, b6[1] + bh + 50, "next round, then the next step", "s")
    # legend
    lx, ly = 760, 520
    for i, (kind, txt) in enumerate((("run", "one compiled (numba) call for every subhalo of the round"),
                                     ("plain", "bookkeeping, one subhalo at a time, parent before child"))):
        fill, stroke = KIND[kind]
        s.add(f'<rect x="{lx}" y="{ly + 30 * i}" width="26" height="18" rx="4" fill="{fill}" '
              f'stroke="{stroke}" stroke-width="1.6"/>')
        s.text(lx + 36, ly + 14 + 30 * i, txt, "t")
    s.save(os.path.join(STATIC, "evolution_step.svg"))


if __name__ == "__main__":
    workflow()
    evolution_step()
