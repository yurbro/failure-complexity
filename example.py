"""Section 5 of the paper: integral gain of a PID controller that is tested for three gain factors, d = 2.

Plant 1/(s+1)^4, k_P = 2. A trial is a success if the loop is stable with all gains multiplied by 1/2, 1
and 2 (this does not imply stability for the factors in between). The closure of the set of successful
pairs (k_D, k_I) is a pentagon C (checked below against the eigenvalues of the closed loop). Prior
knowledge: U = triangle (0,0), (8,0), (4,2) and W = [0,12] x [0,8]. All computations use the scaled
coordinates (k_D/12, k_I/8), so that W is the unit square, B(x_0, r) lies in U and W lies in B(x_0, D)
with x_0 = (1/3, 1/9), r = 1/9, D = 10/9.

Two methods:
  cg      Algorithm 1 with its exact constants. The procedure of Lemma 2 would need 1e17 trials and more,
          so the trials are not executed one by one. A tested point x_0 + (1-s)(z-x_0) + s r v moves on a
          segment, and the set that answers "success" is an intersection of half-planes, so the first
          failing index j of every direction v follows in closed form. The net V consists of equally
          spaced directions, tested by increasing angle from (1, 0). The earliest failure is attained near
          the normal of one half-plane, so only net points near the normals are examined (check() compares
          this with one-by-one testing for coarse nets).
  planar  Algorithm 2 (golden-section search over rays) with the stopping test of Section 4.4, and without
          it (full). With two = True, each ray is searched with at most two failures: every ceil(sqrt n)-th
          of the n candidate points first, then one block.
Two kinds of answers: the plant, and the adversary of Theorem 1 on an affine image of F_2 that lies
between U and W.

Run: python example.py. It writes example.json and prints one line per accuracy. figures/make_figs.py
draws Fig. 3 from the same functions, and table1.py prints Table 1 from example.json. The computation
needs 80-bit extended precision (numpy.longdouble on x86 with Linux or macOS).
"""

import json
import math
import numpy as np

F = np.longdouble
if np.finfo(F).eps > 2e-19:
    raise SystemExit("example.py needs 80-bit numbers (numpy.longdouble on x86 with Linux or macOS)")
s2 = np.sqrt(F(2))
p, t, rho = s2 - 1, 2 - s2, 3 - 2 * s2
PI = F("3.14159265358979323846")
SX, SY, KP, d = F(12), F(8), F(2), 2
GAINS = (F(1) / 2, F(1), F(2))


def A(x, y):
    return np.array([F(x), F(y)])


I0 = np.array([A(0, 0), A(8 / SX, 0), A(4 / SX, 2 / SY)])
O0 = np.array([A(0, 0), A(1, 0), A(1, 1), A(0, 1)])


def mu(g, s):
    return 3 + s * np.sqrt(8 - g * KP)  # roots of the odd part for loop gain g


def side(g, s):
    return (
        mu(g, s),
        -4 * mu(g, s) * (mu(g, s) - 1) / g,
    )  # k_I below (s = -1) / above (s = 1) slope * k_D + const


def line(a, b, inside):
    """half-plane n.x <= c through a and b that contains `inside`, |n| = 1"""
    n = np.array([b[1] - a[1], a[0] - b[0]])
    n = n / np.hypot(*n)
    c = n @ a
    return (n, c) if n @ inside <= c else (-n, -c)


def area(P):
    Q = P - P[0]
    return abs((Q[:, 0] * np.roll(Q[:, 1], -1) - Q[:, 1] * np.roll(Q[:, 0], -1)).sum()) / 2


def clip(P, n, c):
    out = []
    v = P @ n - c
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if v[i] <= 0:
            out.append(P[i])
        if (v[i] < 0 < v[j]) or (v[j] < 0 < v[i]):
            out.append(P[i] + (P[j] - P[i]) * v[i] / (v[i] - v[j]))
    return np.array(out)


def centroid(P):
    o = P[0]
    Q = P - o
    x, y = Q[:, 0], Q[:, 1]
    X, Y = np.roll(x, -1), np.roll(y, -1)
    w = x * Y - X * y
    a = w.sum() / 2
    return o + np.array([((x + X) * w).sum(), ((y + Y) * w).sum()]) / (6 * a)


# inscribed circle of I_0, and D
_l = np.array([np.hypot(*(I0[(i + 1) % 3] - I0[(i + 2) % 3])) for i in range(3)])
X0 = (_l[:, None] * I0).sum(0) / _l.sum()
r = 2 * area(I0) / _l.sum()
D = max(np.hypot(*(q - X0)) for q in O0)
DEL = F(1)


class Plant:
    """k_D >= 0, k_I >= 0 and closed loop stable for the three loop gains"""

    def __init__(s):
        m = A(4 / SX, 1 / SY)

        def f(c):
            return lambda x: A(x / SX, (c[0] * x + c[1]) / SY)

        s.H = [(A(-1, 0), F(0)), (A(0, -1), F(0))]
        for g in GAINS:
            s.H += [
                line(f(side(g, -1))(F(0)), f(side(g, -1))(F(20)), m),
                line(f(side(g, 1))(F(8)), f(side(g, 1))(F(20)), m),
            ]
        (a, b), (c, e) = side(GAINS[0], -1), side(GAINS[2], 1)
        s.top = A((e - b) / (a - c) / SX, (a * (e - b) / (a - c) + b) / SY)
        s.opt = s.top[1]
        assert all(n @ s.top <= v + F(1e-15) for n, v in s.H)

    def success(s):
        return s.H

    def failed(s, i):
        pass

    def rule_b(s, q):
        pass


class Adversary:
    """Theorem 1 on the image of F_2 with S_0 mapped to U: k_D = 8 y, k_I = (2/p) h"""

    opt = 1 / p / SY

    def __init__(s):
        s.a, s.b, s.e = A(0, 0), I0[1].copy(), A(4 / SX, 2 / p / SY)
        s.l = 0
        s.m = A(4 / SX, 1 / SY)
        s.H = [(A(0, -1), F(0)), line(s.a, s.e, s.m), line(s.b, s.e, s.m)]

    def sides(s):
        up = s.e - (s.a + s.b) / 2

        def f(u, h):
            return s.a + u * (s.b - s.a) + h * up

        zL, zR = f(t / 2, t), f(1 - t / 2, t)
        return [(zL, line(s.b, zL, s.m)), (zR, line(s.a, zR, s.m))]

    def success(s):
        return s.H + [h for _, h in s.sides()]

    def rule_b(s, q):
        s.failed(
            0
            if any(n @ q > c for n, c in s.H)
            else len(s.H) + (0 if s.sides()[0][1][0] @ q > s.sides()[0][1][1] else 1)
        )

    def failed(s, i):
        n = len(s.H)
        if i < n:
            return  # outside P_l: nothing is stored
        z, h = s.sides()[i - n]
        s.H.append(h)
        c = s.a[1] + p * (s.e[1] - s.a[1])

        def cut(q):
            return q + (z - q) * (c - q[1]) / (z[1] - q[1])

        s.a, s.b, s.e, s.l = cut(s.a), cut(s.b), z, s.l + 1


def first_failure(H, z, psi, win=60):
    """index j and direction v of the first failure, or None; also the number of trials"""
    N = int(np.ceil(PI / (psi / np.sqrt(F(2)))))
    step = 2 * PI / N
    tau = psi**2 * r / (4 * D)
    lt = np.log1p(-tau)
    J = int(np.ceil(np.log(psi) / lt))
    best = None
    N_ = np.array([h[0] for h in H])
    C_ = np.array([h[1] for h in H])
    for n in N_:
        off = np.arange(-win, win + 1)
        k = (
            np.arange(N)
            if N <= 2 * win + 1
            else (int(np.rint(np.arctan2(n[1], n[0]) / step)) + off) % N
        )
        V = np.stack([np.cos(k * step), np.sin(k * step)], 1)
        P0 = X0 + r * V
        num = C_ - P0 @ N_.T
        den = N_ @ z - P0 @ N_.T  # leaves half-plane h at s = num/den
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(den > num, num / den, F(2)).min(1)
        ok = s < 1
        j = np.full(len(k), F(J + 1))
        j[ok] = np.floor(np.log1p(-s[ok]) / lt) + 1
        i = np.flatnonzero(j == j.min())
        i = int(i[k[i].argmin()])
        with np.errstate(divide="ignore", invalid="ignore"):
            h = int(np.where(den[i] > num[i], num[i] / den[i], F(2)).argmin())
        cand = (int(j[i]), int(k[i]), V[i], len(k) if len(k) == N else win - abs(int(off[i])), h)
        if best is None or cand[:2] < best[:2] or (cand[:2] == best[:2] and cand[3] > best[3]):
            best = cand
    if best is None or best[0] > J:
        return None, X0 + (1 - np.exp(J * lt)) * (z - X0), J * N
    j, k, v, edge, h = best
    assert edge > 5  # not at the end of the window
    q = X0 + (1 - np.exp(j * lt)) * (z - X0) + np.exp(j * lt) * r * v
    w = X0 + (1 - np.exp((j - 1) * lt)) * (z - X0)
    a = (q - w) / np.hypot(*(q - w))
    return (q, a, h), None, (j - 1) * N + k + 1


def holds(R, B):
    """does the polygon R contain a translate of the polygon B? The possible shifts form a polygon, clipped from a large square"""
    if len(R) < 3:
        return False
    P = np.array([A(-9, -9), A(9, -9), A(9, 9), A(-9, 9)])
    m = R.mean(0)
    for i in range(len(R)):
        a, b = R[i], R[(i + 1) % len(R)]
        if np.hypot(*(b - a)) < F(1e-17):
            continue
        n, c = line(a, b, m)
        P = clip(P, n, c - (B @ n).max())
        if len(P) < 3:
            return False
    return True


def cg(C, eps, log=None):
    """Algorithm 1, eps in the scaled objective"""
    lam = eps / DEL
    psi = lam * r / (80 * D * (d + 1))
    V0 = area(I0)
    K = int(np.floor(F("2.7") * (d * np.log(DEL / eps) + np.log(area(O0) / V0)))) + 1
    O = O0
    best = X0.copy()
    fails = trials = 0
    hit = None
    for k in range(K):
        R = clip(O, A(0, -1), -best[1])
        if not holds(R, lam * (I0 - I0[0])):
            break  # line 4 of Algorithm 1
        z = centroid(R)
        bad, z1, n = first_failure(C.success(), z, psi)
        trials += n
        if bad is None:
            if z1[1] > best[1]:
                best = z1
        else:
            fails += 1
            q, a, h = bad
            C.failed(h)
            assert a @ (z - q) >= -2 * D * psi * (1 + F(1e-9))
            O = clip(O, a, a @ q + 2 * D * psi)
        if log is not None:
            log.append((z, None if bad is None else (q, a), O))
        if hit is None and C.opt - best[1] <= eps:
            hit = fails
    else:
        k = K
    assert C.opt - best[1] <= eps
    return dict(fails=fails, steps=k, hit=hit, K=K, trials=float(trials))


def planar(C, eps, stop=True, log=None, r_=r, D_=D, x0=None, inside=None, two=False, detail=None):
    """Algorithm 2: golden-section search over the rays x_0 + h (u, 1), one failure per ray. C.success() are the half-planes
    that answer "success"; points with inside(q) false are known to be infeasible and are not tested. stop: test of Section 4.4.
    The trials on a ray are h0 (1+zeta)^j, j = 1, 2, ... The first failing j follows from the exit point (checked below).
    """
    x0 = X0 if x0 is None else x0
    ze = eps / (4 * D_)
    lz = np.log1p(ze)
    K2 = int(np.ceil(F("2.08") * np.log(4 * D_**3 / (r_**2 * eps))))
    th = (np.sqrt(F(5)) - 1) / 2
    rays = {}
    fails = trials = 0
    hit = None
    n_ = int(np.floor(np.log(D_ / r_) / lz)) + 1
    assert not two or not isinstance(C, Adversary)  # the n_-th point is outside B(x0, D)

    def height(u):
        nonlocal fails, trials, hit

        def q(h):
            return x0 + h * A(u, 1)

        H = C.success()
        h0 = r_ / np.sqrt(1 + u * u)
        v = A(u, 1)
        m = min((c - n @ x0) / (n @ v) for n, c in H if n @ v > 0)
        j = int(np.floor(np.log(m / h0) / lz)) + 1

        def good(h):
            return all(n @ q(h) <= c for n, c in H)

        while good(h0 * np.exp(j * lz)):
            j += 1
        while j > 1 and not good(h0 * np.exp((j - 1) * lz)):
            j -= 1
        h = h0 * np.exp((j - 1) * lz)
        bad = q(h0 * np.exp(j * lz))
        known = inside is not None and not inside(bad)
        C.rule_b(bad)
        rays[u] = h
        assert j <= n_
        if two:  # candidates 1 ... n on this ray: inside B(x0, D) and the admissible range
            lo, hi = j, n_
            while inside is not None and lo < hi:
                mid = (lo + hi) // 2
                lo, hi = (mid + 1, hi) if inside(q(h0 * np.exp(mid * lz))) else (lo, mid)
            n = hi - 1
            blk = max(math.isqrt(max(n - 1, 0)) + 1, 1)
            k = -(-j // blk)
            f1 = k * blk <= n
            e2 = min(k * blk - 1, n)
            trials += min(k, n // blk) + min(j, e2) - (k - 1) * blk
            fails += f1 + (j <= e2)
            if detail is not None:
                detail.append((n, j, min(k, n // blk) + min(j, e2) - (k - 1) * blk, f1 + (j <= e2)))
        else:
            trials += j - known
            fails += not known
        if hit is None and C.opt - x0[1] - h <= eps:
            hit = fails
        if log is not None:
            log.append((u, h, j, known))
        return h

    def proved(a, b):
        """do the tested rays prove 1/H >= 1/(h + eps) on [a, b]? Every pair (failure on u1, success on u2) gives a line that is
        a lower bound on the side of u1 away from u2; the intervals where a line reaches the level have to cover [a, b]
        """
        lev = 1 / (max(rays.values()) + eps)
        I = []
        for u1, h1 in rays.items():
            g1 = 1 / (h1 * (1 + ze))
            if g1 < lev:
                continue
            for u2, h2 in rays.items():
                if u2 == u1:
                    continue
                sl = (g1 - 1 / h2) / (u1 - u2)
                sg = 1 if u1 > u2 else -1
                end = sg * F(1e9) if sl * sg >= 0 else u1 + (lev - g1) / sl
                I.append((min(u1, end), max(u1, end)))
        x = a
        for lo, hi in sorted(I):
            if lo > x:
                break
            x = max(x, hi)
        return x >= b

    a, b = -D_ / r_, D_ / r_
    u = [b - th * (b - a), a + th * (b - a)]
    h = [height(x) for x in u]
    n = 2
    while n < K2 and not (stop and proved(a, b)):
        if h[0] >= h[1]:
            b = u[1]
            u = [b - th * (b - a), u[0]]
            h = [height(u[0]), h[0]]
        else:
            a = u[0]
            u = [u[1], a + th * (b - a)]
            h = [h[1], height(u[1])]
        n += 1
    best = max(rays.values())
    err = C.opt - x0[1] - best
    assert -F(1e-15) <= err <= eps, (float(err), float(eps))
    bound = K2 * ((4 * D_ / eps + 1) * np.log(D_ / r_) + 1)
    assert two or (trials <= bound and fails <= n <= K2)
    assert not two or (fails <= 2 * n and trials <= 2 * n * (math.isqrt(n_ - 1) + 1))
    return dict(
        fails=fails, rays=n, K=K2, hit=hit, trials=trials, bound=float(bound), err=float(err)
    )


def check():
    rng = np.random.default_rng(1)
    n = 0
    # pentagon against closed-loop eigenvalues of s(s+1)^4 + g (k_D s^2 + k_P s + k_I), g = 1/2, 1, 2
    m = 100000
    kd, ki = rng.uniform(-2, 12, m), rng.uniform(-1, 7, m)
    st = tri = np.ones(m, bool)
    for g in map(float, GAINS):
        M = np.zeros((m, 5, 5))
        M[:, range(1, 5), range(4)] = 1
        M[:, 0, :] = -np.stack(
            [np.full(m, 4.0), np.full(m, 6.0), 4 + g * kd, np.full(m, 1 + g * float(KP)), g * ki], 1
        )
        s1 = np.linalg.eigvals(M).real.max(1) < 0
        (a, b), (c, e) = [tuple(map(float, side(F(g), s))) for s in (-1, 1)]
        t1 = (ki > 0) & (ki < a * kd + b) & (ki > c * kd + e)
        assert (s1 == t1).all()
        st = st & s1
        tri = tri & t1
    G = np.exp(np.linspace(-np.log(2), np.log(2), 20001))
    x = Plant().top * [SX, SY]
    assert (x[1] <= side(G, -1)[0] * x[0] + side(G, -1)[1] + 1e-12).all() and (
        x[1] >= side(G, 1)[0] * x[0] + side(G, 1)[1] - 1e-12
    ).all()
    for q in I0:
        assert all(n_ @ q <= c + F(1e-15) for n_, c in Plant().H) and all(
            n_ @ q <= c + F(1e-15) for n_, c in Adversary().success()
        )
    for psi in (F(".3"), F(".1"), F(".03")):
        for i in range(30):
            C = Plant() if i % 3 == 0 else Adversary()
            z = A(rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95))
            for _ in range(rng.integers(0, 4)):
                C.failed(len(C.H) + int(rng.integers(0, 2))) if i % 3 else None
            H = C.success()
            bad, z1, cnt = first_failure(H, z, psi, win=20)
            N = int(np.ceil(PI / (psi / np.sqrt(F(2)))))
            V = np.stack([np.cos(np.arange(N) * 2 * PI / N), np.sin(np.arange(N) * 2 * PI / N)], 1)
            lt = np.log1p(-(psi**2) * r / (4 * D))
            J = int(np.ceil(np.log(psi) / lt))
            found = None
            for j0 in range(1, J + 1, 4000):
                j = np.arange(j0, min(J, j0 + 3999) + 1)
                e = np.exp(j * lt)
                c = X0 + (1 - e)[:, None] * (z - X0)
                fail = np.zeros((len(j), N), bool)
                for a_, b_ in H:
                    fail |= (c @ a_)[:, None] + e[:, None] * r * (V @ a_)[None] > b_
                if fail.any():
                    i_ = int(np.argmax(fail.ravel()))
                    found = (j0 - 1) * N + i_ + 1
                    break
            assert (found is None) == (bad is None) and cnt == (found or J * N), (
                float(psi),
                cnt,
                found,
            )
            n += 1
    print(
        "pentagon agrees with",
        m,
        "eigenvalue tests per loop gain, the maximizer is feasible for all loop gains in [1/2, 2]; closed form agrees with one-by-one testing in",
        n,
        "cases",
    )


if __name__ == "__main__":
    check()
    out = []
    H_ = 2 / p  # k_I height of the image of T
    print(
        "x0",
        X0 * [SX, SY],
        X0,
        "r",
        r,
        "D",
        D,
        "maximizer",
        Plant().top * [SX, SY],
        "adversary optimum",
        H_ / 2,
    )

    def W(q):
        return 0 <= q[0] <= 1 and 0 <= q[1] <= 1

    for e in ["0.5", "0.2", "0.1", "0.05", "0.02", "0.01", "0.005", "0.002", "0.001"]:
        eps = F(e) / SY
        low = max(0, int(np.ceil(np.log(H_ / (2 * F(e))) / np.log(1 / rho))) - 1)
        row = dict(
            eps=float(e),
            lower=low,
            plant=cg(Plant(), eps),
            adversary=cg(Adversary(), eps),
            planar_plant=planar(Plant(), eps, inside=W),
            planar_adversary=planar(Adversary(), eps, inside=W),
            two_plant=planar(Plant(), eps, inside=W, two=True),
            full_plant=planar(Plant(), eps, stop=False, inside=W),
            full_adversary=planar(Adversary(), eps, stop=False, inside=W),
        )
        row["upper"] = row["plant"]["K"]
        out.append(row)
        print(
            e,
            "lower",
            low,
            *(
                f"| {k} {row[k]['fails']} (hit {row[k]['hit']}, {row[k]['trials']:.1e}, {row[k].get('steps', row[k].get('rays'))})"
                for k in (
                    "plant",
                    "adversary",
                    "planar_plant",
                    "planar_adversary",
                    "two_plant",
                    "full_plant",
                    "full_adversary",
                )
            ),
            "| K",
            row["upper"],
            "K2",
            row["planar_plant"]["K"],
            flush=True,
        )
    json.dump(out, open("example.json", "w"), indent=1)
