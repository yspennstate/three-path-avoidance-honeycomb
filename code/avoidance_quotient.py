"""Masses Z_I and the avoidance quotient Y for the two-chamber domains.

The calculation follows the bands of the domain and keeps the connectivity of
the vertical edges in use, for any width. In one band the vertices form a
line. Once the edges used below and above the band are fixed, the marked
vertices are joined in consecutive pairs along that line, so a step consists
of a choice of the edges used above. The 5 by 5 and 3 by 3 matrices of the
paper are not used here; they are compared with the results at the end.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import log, sqrt
import sys

import numpy as np

X = (2 + sqrt(2)) ** -0.5
T, U = X ** 2, X ** 3


def step(states, width, sign, targets=None):
    """One band. A state is a tuple of (pin, label) with label ('s', i) for a
    source and ('a', partner pin) for an arc. sign +1: line order
    E0 O0 E1 O1 ...; sign -1: O0 E0 O1 E1 ..."""
    new = defaultdict(float)
    subsets = targets if targets is not None else [
        c for k in range(1, width + 1) for c in combinations(range(width), k)]
    e = (lambda i: 2 * i) if sign > 0 else (lambda i: 2 * i + 1)
    o = (lambda i: 2 * i + 1) if sign > 0 else (lambda i: 2 * i)
    for st, w in states.items():
        lab = dict(st)
        for out in subsets:
            if (len(lab) + len(out)) % 2:
                continue
            marks = sorted([(e(i), 'i', i) for i in lab] +
                           [(o(i), 'o', i) for i in out])
            mate, n = {}, 0
            for a, b in zip(marks[::2], marks[1::2]):
                n += b[0] - a[0] + 1
                mate[a[1:]] = b[1:]
                mate[b[1:]] = a[1:]
            res, seen, ok = {}, set(), True
            for i in out:
                cur = mate[('o', i)]
                while cur[0] == 'i':
                    seen.add(cur[1])
                    l = lab[cur[1]]
                    if l[0] == 's':
                        break
                    seen.add(l[1])
                    cur = mate[('i', l[1])]
                res[i] = lab[cur[1]] if cur[0] == 'i' else ('a', cur[1])
            if len(seen) != len(lab):
                ok = False          # loop, or two sources joined
            if ok:
                new[tuple(sorted(res.items()))] += w * X ** n
    return new


@lru_cache(maxsize=None)
def chamber(I, L):
    """Weights of the lower chamber by the state of the three connectors."""
    W, mid = 4 * L + 1, 2 * L - 1
    st = {tuple((L * (i + 1), ('s', i)) for i in I): 1.0}
    for _ in range(2 * L - 1):
        st = step(st, W, 1)
    inner = [c for k in (1, 2, 3) for c in combinations(range(mid, mid + 3), k)]
    st = step(st, W, 1, inner)
    return {tuple((p - mid, l if l[0] == 's' else ('a', l[1] - mid))
                  for p, l in k): v for k, v in st.items()}


def mass(I, L, word):
    """Z_I for chambers with parameter L and the given channel word.

    A half turn exchanges the two chambers. It sends connector p to 2 - p and
    source i to 2 - i, so the upper weights come from the lower ones."""
    st = dict(chamber(I, L))
    for s in word:
        st = step(st, 3, s)
    upper = chamber(tuple(sorted(2 - i for i in I)), L)
    tot = 0.0
    for a, v in st.items():
        for b, w in upper.items():
            up = {2 - p: (('s', 2 - l[1]) if l[0] == 's' else ('a', 2 - l[1]))
                  for p, l in b}
            lo = dict(a)
            if set(up) == set(lo) and joined(lo, up):
                tot += v * w
    return tot


def joined(lo, up):
    """The two halves form exactly the prescribed through paths."""
    seen = 0
    for p, l in lo.items():
        if l[0] != 's':
            continue
        cur, side = p, up
        while True:
            seen += 1
            m = side[cur]
            if m[0] == 's':
                break
            cur, side = m[1], (lo if side is up else up)
        if side is lo or m != l:
            return False
    return seen == len(lo)


def brute(word, I):
    """Direct enumeration in a bare channel of width three (ports 0, 1, 2)."""
    adj, h = defaultdict(list), 0
    ev, od = [], []
    for j, s in enumerate(word):
        line = []
        for i in range(3):
            pair = [('E', j, i), ('O', j, i)]
            line += pair if s > 0 else pair[::-1]
        for a, b in zip(line, line[1:]):
            adj[a].append(b)
            adj[b].append(a)
        if j:
            for i in range(3):
                adj[('O', j - 1, i)].append(('E', j, i))
                adj[('E', j, i)].append(('O', j - 1, i))
    H = len(word)

    def paths(a, b):
        out, path = [], [a]

        def rec():
            if path[-1] == b:
                out.append(frozenset(path))
                return
            for y in adj[path[-1]]:
                if y not in path:
                    path.append(y)
                    rec()
                    path.pop()
        rec()
        return out
    P = [paths(('E', 0, i), ('O', H - 1, i)) for i in I]
    tot = 0.0

    def go(k, used, w):
        nonlocal tot
        if k == len(P):
            tot += w
            return
        for p in P[k]:
            if not (p & used):
                go(k + 1, used | p, w * X ** len(p))
    go(0, frozenset(), 1.0)
    return tot


def bare(word, I):
    st = {tuple((i, ('s', i)) for i in I): 1.0}
    for s in word[:-1]:
        st = step(st, 3, s)
    st = step(st, 3, word[-1], [tuple(I)])
    return sum(v for k, v in st.items() if all(l == ('s', p) for p, l in k))


SUB = [c for k in (1, 2, 3) for c in combinations(range(3), k)]


def quotient(L, word):
    Z = {I: mass(I, L, word) for I in SUB}
    return (Z[0, 1, 2] * Z[0, ] * Z[1, ] * Z[2, ]
            / (Z[0, 1] * Z[0, 2] * Z[1, 2]))


def main():
    worst = 0.0
    for word in ((1, 1, -1), (1, -1, 1, -1), (-1, -1, 1, 1)):
        for I in SUB:
            a, b = brute(word, I), bare(word, I)
            worst = max(worst, abs(a / b - 1))
    print("direct enumeration against band steps, largest relative error",
          f"{worst:.1e}", "PASS" if worst < 1e-10 else "FAIL")
    if worst >= 1e-10:
        raise SystemExit(1)
    P = np.array([[1, T, 0], [1, 1, T], [1, 1, 1]])
    S = np.array([[1, T, T * T, U, 0], [1, 1, T, U, 0], [T, 1, 1, 0, U],
                  [0, U, U, T * T, 0], [U, 0, 0, 0, T * T]])
    J3 = np.eye(3)[::-1]
    J5 = np.zeros((5, 5))
    for i, j in enumerate((2, 1, 0, 4, 3)):
        J5[i, j] = 1
    rad = lambda M: max(abs(np.linalg.eigvals(M)))
    al, be, ga, de = rad(S), rad(S @ J5), rad(P), rad(P @ J3)
    A, B = log(al / ga), log(be / de)
    print(f"alpha {al:.6f} beta {be:.6f} gamma {ga:.6f} delta {de:.6f}")
    print(f"A {A:.6f} B {B:.6f} A/|B| {A / -B:.6f}")
    for L in [int(a) for a in sys.argv[1:]] or [1, 2]:
        print(f"L = {L}:  m  n   Y   log Y - 6mA - 6nB")
        for m, n in ((1, 1), (2, 2), (4, 4), (8, 8), (12, 4), (4, 12),
                     (16, 16), (30, 5), (5, 30)):
            w = (1,) * m + (-1,) * m + (1, -1) * n
            y = quotient(L, w)
            print(f"        {m:2d} {n:2d}  {y:.6g}  {log(y) - 6 * m * A - 6 * n * B:.8f}",
                  flush=True)


if __name__ == "__main__":
    main()
