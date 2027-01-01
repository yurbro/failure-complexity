"""Writes figures/profile.tex (Fig. 1), figures/plane.tex (Fig. 2) and figures/pid.tex (Fig. 3).

Run it from the folder that contains example.py: python figures/make_figs.py
"""

import sys

sys.path.insert(0, ".")
import numpy as np
import example as X

p = 2**0.5 - 1
t = 2 - 2**0.5
rho = 3 - 2 * 2**0.5
V = lambda *a: np.array(a, float)


# ---------- Fig. 1
def sides(a, b, e):
    up = e - (a + b) / 2

    def f(u, h):
        return a + u * (b - a) + h * up

    return f(t / 2, t), f(1 - t / 2, t), f(0.5, p)  # apexes of A^-, A^+ and of their intersection


def step(poly, a, b, e, s):
    """poly: vertices from the left base corner of T to the right one, with a, e, b consecutive"""
    zm, zp, _ = sides(a, b, e)
    z = zm if s == "-" else zp
    c = a[1] + p * (e[1] - a[1])

    def cut(q):
        return q + (z - q) * (c - q[1]) / (z[1] - q[1])

    i = next(k for k, q in enumerate(poly) if q is e)
    na, nb = cut(a), cut(b)
    return poly[:i] + [na, z, nb] + poly[i + 1 :], na, nb, z


def build(seq):
    a, b, e = V(0, 0), V(1, 0), V(0.5, 1)
    out = [([a, e, b], a, b, e)]
    for s in seq:
        out.append(step(*out[-1], s))
    return out


def path(P, f, close=True):
    return "--".join("(%.3f,%.3f)" % tuple(f(q)) for q in P) + ("--cycle" if close else "")


o = [
    "% Fig. 1, construction of a profile. Units: mm",
    r"\begin{tikzpicture}[font=\footnotesize,line join=round,x=1mm,y=1mm]",
]
w = o.append
B = build("-+-+-+-+")


# (a)
def f(q):
    return V(3 + 42 * q[0], 34 * q[1])


a, b, e = B[0][1:]
zm, zp, zi = sides(a, b, e)
w(r"\fill[black!13] %s;" % path([a, zi, b], f))
w(r"\draw[black!55,thin] %s;" % path([a, b, e], f))
w(r"\draw[cA,thick] %s;" % path([a, b, zm], f))
w(r"\draw[cA,thick,densely dashed] %s;" % path([a, zp, b], f, False))
for q, l in ((zi, "p"), (zp, "t"), (e, "1")):
    x, y = f(q)
    w(
        r"\draw[black!55,very thin] (%.2f,%.2f)--(48,%.2f) node[right,black,inner sep=1.5pt]{$%s$};"
        % (x, y, y, l)
    )
w(r"\node[cA,left,inner sep=1pt] at (%.2f,%.2f) {$T^{\sub{-}}$};" % tuple(f(zm) + V(-1.2, 1.5)))
w(r"\node[cA,right,inner sep=1pt] at (%.2f,%.2f) {$T^{\sub{+}}$};" % tuple(f(zp) + V(1.4, 1.7)))
w(r"\node[left] at (%.2f,%.2f) {$T$};" % tuple(f(V(0.455, 0.91))))
w(r"\node at (%.2f,%.2f) {$S_{\sub{0}}$};" % tuple(f(V(0.5, 0.16))))
w(r"\node[below] at (3,0) {$0$}; \node[below] at (45,0) {$1$}; \node[below] at (24,0) {$y$};")
w(r"\node at (24,-8.5) {(a)};")
# (b) neighbourhood of A_1, heights .372 to .5858
P1, a, b, e = B[1]
zm, zp, zi = sides(a, b, e)
y0, y1, h0, h1 = 0.165, 0.56, 0.392, 0.5858


def f(q):
    return V(62 + 48 * (q[0] - y0) / (y1 - y0), 34 * (q[1] - h0) / (h1 - h0))


low = [V(h0 / 2, h0), a, zi, b, V(1 - h0 / (2 * p), h0)]
w(r"\fill[black!13] %s;" % path(low, f))
w(
    r"\draw[black!75,thin] %s; \draw[black!75,thin] %s;"
    % (path(low[:2], f, False), path(low[3:], f, False))
)
w(r"\draw[black!55,thin] %s;" % path([a, e, b], f, False))
w(r"\draw[black!55,very thin] %s;" % path([a, b], f, False))
w(r"\draw[cA,thick] %s;" % path([a, zm, b], f, False))
w(r"\draw[cA,thick,densely dashed] %s;" % path([a, zp, b], f, False))
for q, l in ((b, "h_{\\sub{1}}"), (zi, "h_{\\sub{2}}")):
    x, y = f(q)
    w(
        r"\draw[black!55,very thin] (%.2f,%.2f)--(110,%.2f) node[right,black,inner sep=1.5pt]{$%s$};"
        % (x, y, y, l)
    )
w(
    r"\node[cA,left,inner sep=1pt] at (%.2f,%.2f) {$A_{\sub{1}}^{\sub{-}}$};"
    % tuple(f(zm) + V(-1.2, 1.2))
)
w(
    r"\node[cA,right,inner sep=1pt] at (%.2f,%.2f) {$A_{\sub{1}}^{\sub{+}}$};"
    % tuple(f(zp) + V(1.3, 1.6))
)
w(
    r"\node[right] at (%.2f,%.2f) {$A_{\sub{1}}$};"
    % tuple(f(e * 0.93 + (b * 0.5 + a * 0.5) * 0.07) + V(0.8, 0.6))
)
w(r"\node at (%.2f,%.2f) {$S_{\sub{1}}$};" % tuple(f(V(0.345, 0.425))))
x, y = f(V(0.405, 0.432))
w(r"\fill (%.2f,%.2f) circle (.65);" % (x, y))
x, y = f(0.42 * zm + 0.33 * zi + 0.25 * a)
w(
    r"\draw[thick] (%.2f,%.2f)--+(1.7,1.7) (%.2f,%.2f)--+(1.7,-1.7);"
    % (x - 0.85, y - 0.85, x - 0.85, y + 0.85)
)
w(r"\node at (86,-8.5) {(b)};")


# (c) P_0, P_1 and F
def f(q):
    return V(126 + 46 * q[0], 34 * q[1])


S = [V(0, 0), P1[1], zi, P1[3], V(1, 0)]
w(r"\fill[black!13] %s;" % path(S, f))
w(r"\draw[black!45,thin] %s;" % path(B[0][0], f))
w(r"\draw[cA,thin] %s;" % path(B[1][0], f))
w(r"\draw[black,thick] %s;" % path(B[7][0], f))
x, y = f(V(0, 0.5))
w(
    r"\draw[black!55,very thin] (%.2f,%.2f)--(%.2f,%.2f) node[right,black,inner sep=1.5pt]{$1/2$};"
    % (*f(V(0.36, 0.5)), 174, y)
)
w(r"\node[right] at (%.2f,%.2f) {$P_{\sub{0}}$};" % tuple(f(V(0.60, 0.84))))
w(
    r"\draw[black!55,very thin] (%.2f,%.2f)--(%.2f,%.2f) node[left,cA,inner sep=1pt]{$P_{\sub{1}}$};"
    % (*f(V(0.285, 0.562)), *f(V(0.20, 0.70)))
)
w(r"\node at (%.2f,%.2f) {$S_{\sub{1}}$};" % tuple(f(V(0.45, 0.2))))
w(
    r"\draw[black!55,very thin] (%.2f,%.2f)--(%.2f,%.2f) node[left,black,inner sep=1pt]{$F_\sigma$};"
    % (*f(V(0.10, 0.17)), *f(V(0.03, 0.30)))
)
w(r"\node[below] at (126,0) {$0$}; \node[below] at (172,0) {$1$}; \node[below] at (149,0) {$y$};")
w(r"\node at (149,-8.5) {(c)};")
w(r"\end{tikzpicture}")
open("figures/profile.tex", "w").write("\n".join(o) + "\n")


# ---------- Fig. 2: the balls that shrink toward z, the first failure q and the halfspace that it gives (steps larger than in Lemma 2)
def U(deg):
    return V(np.cos(np.radians(deg)), np.sin(np.radians(deg)))


R0, Z, RT = 0.6, V(4.35, 0.9), 0.835
cen = [Z * (1 - RT**j) for j in range(4)]
rad = [R0 * RT**j for j in range(4)]
an, off = 20, 1.95
a, ap = U(an), U(an + 90)
C = [off * a - 1.22 * ap, off * a + 0.95 * ap, V(-0.45, 1.22), V(-0.95, -0.55), V(0.9, -1.0)]


def inside(q):
    return all(
        (C[(k + 1) % 5] - C[k])[0] * (q - C[k])[1] - (C[(k + 1) % 5] - C[k])[1] * (q - C[k])[0] >= 0
        for k in range(5)
    )


grid = [20 + 30 * k for k in range(12)]
first = 50
q = cen[3] + rad[3] * U(first)
wj = cen[2]
ah = (q - wj) / np.hypot(*(q - wj))
gap = 0.075
assert (
    all(inside(cen[j] + rad[j] * U(g)) for j in (0, 1, 2) for g in grid)
    and not inside(q)
    and all(ah @ (x - q) < gap for x in C)
)
print(
    "Fig. 2: angle between a and a-hat %.1f deg, q outside C by %.2f mm"
    % (np.degrees(np.arccos(a @ ah)), 14 * (a @ q - off))
)


def f(x):
    return 14 * V(*x)


o = [
    "% Fig. 2, trial procedure. Units: mm",
    r"\begin{tikzpicture}[font=\footnotesize,line join=round,>=stealth,x=1mm,y=1mm]",
]
w = o.append
w(r"\draw[black,thick] %s;" % path(C, f))
w(r"\draw[black!45,very thin] %s;" % path([cen[0], Z], f, False))
for j in range(4):
    w(
        r"\draw[%s] (%.2f,%.2f) circle (%.2f);"
        % ("black!85" if j in (0, 3) else "black!45,thin", *f(cen[j]), 14 * rad[j])
    )
for j in (1, 2, 3):
    for g in grid:
        x = cen[j] + rad[j] * U(g)
        if j < 3 or 110 <= g <= 290:
            assert inside(x)
            w(r"\fill[black!70] (%.2f,%.2f) circle (.24);" % tuple(f(x)))
tg = V(-ah[1], ah[0])
m_ = q + gap * ah
w(r"\draw[cB,densely dashed,thick] %s;" % path([m_ - 1.75 * tg, m_ + 1.35 * tg], f, False))
w(r"\draw[black!45,very thin] %s;" % path([wj, q], f, False))
w(
    r"\draw[->,black] (%.2f,%.2f)--(%.2f,%.2f) node[right,inner sep=1.5pt,yshift=-1.5pt] {$a$};"
    % (*f(q), *f(q + 0.8 * a))
)
w(
    r"\draw[->,cB,thick] (%.2f,%.2f)--(%.2f,%.2f) node[above,inner sep=2pt] {$\hat a$};"
    % (*f(q), *f(q + 0.8 * ah))
)
w(r"\fill (%.2f,%.2f) circle (.32) node[below] {$x_{\sub{0}}$};" % tuple(f(cen[0])))
w(r"\fill (%.2f,%.2f) circle (.4) node[right] {$z$};" % tuple(f(Z)))
w(r"\fill (%.2f,%.2f) circle (.32) node[below,inner sep=2.5pt] {$w$};" % tuple(f(wj)))
w(r"\fill[cB] (%.2f,%.2f) circle (.5);" % tuple(f(q)))
w(r"\node[cB,inner sep=0pt] at (%.2f,%.2f) {$q$};" % tuple(f(q) + V(3.3, -1.5)))
w(r"\node at (%.2f,%.2f) {$C$};" % tuple(f(V(-0.25, 0.92))))
w(r"\draw[black!60,very thin,<->] (%.2f,%.2f)--(%.2f,%.2f);" % (*f(cen[0]), *f(R0 * U(135))))
w(r"\node at (%.2f,%.2f) {$r$};" % tuple(f(V(-0.10, 0.29))))
for j, l, g in ((1, "1", 262), (3, "j", 285)):
    x = cen[j] + rad[j] * U(g)
    w(
        r"\draw[black!60,very thin] (%.2f,%.2f)--(%.2f,%.2f) node[below,black,inner sep=1pt] {$E_{\sub{%s}}$};"
        % (*f(x), *f(x + V(0.03, -0.2)), l)
    )
w(r"\node[inner sep=1pt] at (%.2f,%.2f) {$E_{\sub{0}}$};" % tuple(f(V(-0.62, -0.36))))
w(r"\end{tikzpicture}")
open("figures/plane.tex", "w").write("\n".join(o) + "\n")

# ---------- Fig. 3: PID example, eps = 0.2
EPS = "0.2"
eps = X.F(EPS) / X.SY
SC = V(12, 8)
PL = X.Plant()
x0 = X.X0.astype(float) * SC
I0 = [q.astype(float) * SC for q in X.I0]
P = X.O0
for n_, c_ in PL.H:
    P = X.clip(P, n_, c_)
P = [q.astype(float) * SC for q in P]
top = PL.top.astype(float) * SC
print("vertices of C", [q.round(3).tolist() for q in P])
cg, gold = [], []
X.cg(X.Plant(), eps, cg)
res = X.planar(X.Plant(), eps, log=gold, inside=lambda q: 0 <= q[0] <= 1 and 0 <= q[1] <= 1)
o = [
    "% Fig. 3, results for the PID loop. Units: mm",
    r"\begin{tikzpicture}[font=\footnotesize,line join=round,x=1mm,y=1mm]",
]
w = o.append
HX, HY, GW, GH = 12, 8, 35, 30
for k, ox in ((0, 6.5), (1, 47.5)):

    def f(q):
        return V(ox + GW * q[0] / HX, GH * q[1] / HY)

    box = [V(0, 0), V(HX, 0), V(HX, HY), V(0, HY)]
    w(r"\fill[black!13] %s;" % path(I0, f))
    w(r"\begin{scope}\clip %s;" % path(box, f))
    mark = []
    if k == 1:
        for u, h, j, known in gold:  # ray (u, 1) from x_0, h: last successful height
            q = (X.X0.astype(float) + float(h) * V(float(u), 1)) * SC
            w(r"\draw[cB,thin] %s;" % path([x0, q], f, False))
            if not known:
                mark.append(q)
    w(r"\draw[black,thick] %s;" % path(P, f))
    if k == 0:
        for z, bad, _ in cg:
            if bad is None:
                continue
            q = bad[0].astype(float) * SC
            n = bad[1].astype(float) / SC
            dd = V(-n[1], n[0])
            dd = dd / np.hypot(*dd) * 60
            w(r"\draw[cB,densely dashed,thick] %s;" % path([q - dd, q + dd], f, False))
            mark.append(q)
    w(r"\end{scope}")
    w(r"\draw[thin] %s;" % path(box, f))
    for q in mark:
        x, y = f(q)
        w(
            r"\draw[cB,thick] (%.2f,%.2f)--+(1.6,1.6) (%.2f,%.2f)--+(1.6,-1.6);"
            % (x - 0.8, y - 0.8, x - 0.8, y + 0.8)
        )
    x, y = f(x0)
    w(r"\fill (%.2f,%.2f) circle (.5);" % (x, y))
    x, y = f(top)
    w(r"\draw[thin] (%.2f,%.2f) circle (1.3);" % (x, y))
    w(r"\node[inner sep=1pt,below] at (%.2f,%.2f) {$x_{\sub{0}}$};" % tuple(f(x0) + V(1.6, 0.2)))
    if k == 0:
        w(r"\node at (%.2f,%.2f) {$C$};" % tuple(f(V(7.4, 2.6))))
    for v in (0, 4, 8, 12):
        w(
            r"\draw[thin] (%.2f,0)--+(0,.9); \node[below] at (%.2f,0) {$%d$};"
            % (ox + GW * v / HX, ox + GW * v / HX, v)
        )
    for v in (0, 2, 4, 6, 8):
        w(
            r"\draw[thin] (%.2f,%.2f)--+(.9,0);" % (ox, GH * v / HY)
            + (r"\node[left] at (%.2f,%.2f) {$%d$};" % (ox, GH * v / HY, v) if k == 0 else "")
        )
    w(r"\node[below] at (%.2f,-3.6) {$k_{\sub{\mathrm D}}$};" % (ox + GW / 2))
    w(r"\node at (%.2f,-10.8) {(%s)};" % (ox + GW / 2, "ab"[k]))
w(r"\node[rotate=90] at (.6,%.1f) {$k_{\sub{\mathrm I}}$};" % (GH / 2))
w(r"\end{tikzpicture}")
open("figures/pid.tex", "w").write("\n".join(o) + "\n")
print(
    "Algorithm 1 failures at",
    [(bad[0].astype(float) * SC).round(4).tolist() for _, bad, _ in cg if bad is not None],
    "; Algorithm 2:",
    len(gold),
    "rays,",
    res["fails"],
    "failures",
)
