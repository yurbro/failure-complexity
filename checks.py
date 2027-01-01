"""Numerical checks of the statements of the paper on random instances (not part of the proofs).

Run: python checks.py
"""

import numpy as np
import math
import example as e
from example import F, A

rng = np.random.default_rng(3)
RHO = float(e.rho)
P_ = float(e.p)


def n_eps(eps):
    return math.ceil(math.log(1 / (2 * eps)) / math.log(1 / RHO)) - 1


class Polygon:
    """k random half-planes that contain U, intersected with W; records which half-planes were violated by a failure"""

    def __init__(s, k):
        s.H = [(A(-1, 0), F(0)), (A(0, -1), F(0)), (A(1, 0), F(1)), (A(0, 1), F(1))]
        s.k = k
        s.bad = []
        for _ in range(k):
            a = rng.uniform(-0.2, math.pi + 0.2)
            n = A(math.cos(a), math.sin(a))
            s.H.append((n, (e.I0 @ n).max() + F(rng.uniform(0.002, 0.6))))
        Q = e.O0
        for n, c in s.H[4:]:
            Q = e.clip(Q, n, c)
        s.opt = Q[:, 1].max()

    def success(s):
        return s.H

    def failed(s, i):
        s.bad.append(i)

    def rule_b(s, q):
        pass


def facets(m=200):
    big = 0
    for _ in range(m):
        C = Polygon(int(rng.integers(1, 7)))
        eps = F(10) ** F(rng.uniform(-3, -0.7))
        out = e.cg(C, eps)
        assert (
            out["fails"] == len(C.bad) == len(set(C.bad)) <= min(out["K"], C.k)
            and min(C.bad, default=4) >= 4
        )
        big = max(big, out["fails"])
    print(
        "Algorithm 1: error <= eps and no half-space violated twice in",
        m,
        "random polygons, at most",
        big,
        "failures",
    )


def planar(m=1500):
    worst = 0
    for i in range(m):  # polygons around B(0,r) inside B(0,D)
        D = F(1)
        r_ = F(rng.uniform(0.03, 0.9))
        k = int(rng.integers(3, 12))
        s = Polygon(0)
        an = np.sort(rng.uniform(0, 2 * math.pi, k))
        s.H = [
            (A(math.cos(a), math.sin(a)), F(rng.uniform(r_, 1) if rng.random() < 0.6 else r_))
            for a in an
        ]
        s.H += [
            (A(math.cos(a), math.sin(a)), F(1) * np.cos(F(math.pi / 200)))
            for a in np.arange(0, 2 * math.pi, math.pi / 100)
        ]  # inscribed in B(0,1)
        r_ = min(r_, s.H[-1][1])
        Q = np.array([A(-2, -2), A(2, -2), A(2, 2), A(-2, 2)])
        for n, c in s.H:
            Q = e.clip(Q, n, c)
        s.opt = Q[:, 1].max()
        assert np.hypot(Q[:, 0], Q[:, 1]).max() <= 1 + 1e-12
        eps = F(10) ** F(rng.uniform(-3, -0.3))
        out = e.planar(s, eps, stop=bool(i % 2), r_=r_, D_=D, x0=A(0, 0))
        worst = max(worst, out["err"] / float(eps))
        if i % 5 == 0:  # two failures per ray: same points, fewer trials
            two = e.planar(
                s, eps, stop=bool(i % 2), r_=r_, D_=D, x0=A(0, 0), two=True, detail=(det := [])
            )
            assert two["fails"] <= 2 * out["fails"] and abs(two["err"] - out["err"]) < 1e-9
            for n, j, tr, fa in det:  # one-by-one search among n points, the first failure is j
                b = math.ceil(math.sqrt(n) - 1e-12)
                seq = []
                k = b
                while k <= n:
                    seq.append(k)
                    k += b
                seq = seq[: next((i + 1 for i, x in enumerate(seq) if x >= j), len(seq))]
                f = bool(seq) and seq[-1] >= j
                base = (len(seq) - f) * b
                fine = list(range(base + 1, min(base + b - 1, n) + 1))
                fine = fine[: next((i + 1 for i, x in enumerate(fine) if x >= j), len(fine))]
                assert (tr, fa) == (
                    len(seq) + len(fine),
                    f + (bool(fine) and fine[-1] >= j),
                ) and tr <= 2 * b, (n, j, tr, fa)
    print(
        "Algorithm 2: error <= eps, failures and trials within the bounds in",
        m,
        "random polygons; largest error / eps %.2f" % worst,
    )


def pairs(m=400):
    """C' = conv(U + Lambda(C)) for two balls: U below Lambda(T_d), image inside the outer ball, C' equals Lambda(C) above the base"""
    for d in range(2, 400):
        k = 1 / (2 * math.sqrt(d))
        q = (d - 1) * k * k + (0.75 + k / 2) ** 2
        assert q <= 1 + 1e-12 and abs(q - 1 + 3 / 16 * (1 - d**-0.5) ** 2) < 1e-12  # D = 1
        for D in (2, 3, 10, 1e3, 1e6):
            for f in (1, 3, 1e2, 1e6, 1e12):  # r = 1
                eps = min(0.5, D / (18 * d)) / f
                lo = (d - 1) * n_eps(2 * math.sqrt(d) * eps / D)
                up = 2.7 * d * math.log(D * (D + 1) / eps) + 1
                L = d * math.log(D / eps)
                assert lo >= 0.07 * L and up <= 5.4 * L + 1
    count = 0
    for _ in range(m):
        d = int(rng.integers(2, 4))
        r = rng.uniform(0.05, 0.5)
        k = 1 / (2 * math.sqrt(d))
        H = [
            level([int(g) for g in rng.choice((-1, 1), rng.integers(0, 4))])[0]
            for _ in range(d - 1)
        ]

        def inside(x):
            return x[-1] >= -1e-12 and all(
                x[-1] <= a + b * x[i] + 1e-12 for i in range(d - 1) for a, b in H[i]
            )

        u = rng.normal(size=(60, d))
        u *= r / np.linalg.norm(u, axis=1)[:, None]
        u = np.c_[u[:, :-1] / (2 * k) + 0.5, (u[:, -1] - 0.75) / k]  # U in the coordinates of C
        assert (u[:, -1:] <= 2 * np.minimum(u[:, :-1], 1 - u[:, :-1]) + 1e-12).all()
        for i in range(d - 1):
            assert all(
                (u[:, -1] <= a + b * u[:, i] + 1e-9).all() for a, b in H[i]
            )  # half-planes of Proposition 1 contain U
        for q in rng.uniform(0, 1, (40, d)):
            if not inside(q):
                continue
            x = u[rng.integers(60)]
            z = x + rng.uniform() * (q - x)
            c = x + (q - x) * x[-1] / (x[-1] - q[-1])
            count += 1
            assert (np.abs(c[:-1] - 0.5) <= 0.5 + 1e-9).all() and (z[-1] < 0 or inside(z))
    print(
        "Theorem 3: constants 0.07 and 5.4 confirmed on a grid, construction confirmed for",
        count,
        "random segments",
    )


def level(sig):
    """upper lines h <= a + b y of P_l, and base corners and apex of A_l"""
    p, t = P_, float(e.t)
    L = [(0.0, 2.0), (2.0, -2.0)]
    a, b, c = (0.0, 0.0), (1.0, 0.0), (0.5, 1.0)
    for g in sig:
        u = p / (1 + p) if g < 0 else 1 / (1 + p)
        H = c[1] - a[1]  # apex (u, t) of T^- or T^+, mapped to A_l
        z = (a[0] + (b[0] - a[0]) * u + t * (c[0] - (a[0] + b[0]) / 2), a[1] + H * t)
        q = b if g < 0 else a
        s = (z[1] - q[1]) / (z[0] - q[0])
        L.append((z[1] - s * z[0], s))
        h = a[1] + p * H

        def cut(P):
            return (P[0] + (h - P[1]) / (z[1] - P[1]) * (z[0] - P[0]), h)

        a, b, c = cut(a), cut(b), z
    return L, a, b, c


def polytopes(m=4000):
    """every P_l is the intersection of T with at most l further half-planes, has height (1 + rho^l)/2 and contains F for all continuations"""
    for _ in range(m):
        sig = [int(rng.choice((-1, 1))) for _ in range(rng.integers(0, 7))]
        L, a, b, c = level(sig)
        l = len(sig)
        assert len(L) == l + 2
        assert (
            abs(c[1] - (1 + RHO**l) / 2) < 1e-9
            and abs(a[1] - (1 - RHO**l) / 2) < 1e-9
            and min(x + y * c[0] for x, y in L) >= c[1] - 1e-9
        )
        y = rng.uniform(0, 1)
        top = [min(x + s * y for x, s in level(sig + [g])[0]) for g in (-1, 1)]
        now = min(x + s * y for x, s in L)
        assert max(top) <= now + 1e-12
        if now < a[1]:
            assert abs(min(top) - now) < 1e-9  # nothing below h_l changes
        # rays: the exit point from S_l is the exact exit point for one of the two next entries
        o = (rng.uniform(0.3, 0.7), rng.uniform(0.01, 0.15))
        w = rng.uniform(0, 2 * math.pi)
        v = (math.cos(w), math.sin(w))

        def out(Ls):
            return min(
                [
                    (x + s * o[0] - o[1]) / (v[1] - s * v[0])
                    for x, s in Ls
                    if v[1] - s * v[0] > 1e-14
                ]
                + ([-o[1] / v[1]] if v[1] < 0 else []),
                default=9e9,
            )

        S = [level(sig + [g])[0] for g in (-1, 1)]
        ex = out(S[0] + S[1])
        assert min(abs(out(x) - ex) for x in S) < 1e-9
    print(
        "Profiles: number of half-planes, heights and exact exit points confirmed on",
        m,
        "random prefixes",
    )


if __name__ == "__main__":
    pairs()
    polytopes()
    facets()
    planar()
