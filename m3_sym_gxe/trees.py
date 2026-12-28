# 基于符号回归的多基因组合分析方法（SymG×E）
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
import numpy as np
from scipy.linalg import orth

MAX_OPS = 5
MAX_VARS = 3
EPS = 0.5
SEED = 20261213

def freeze(t):
    return t if isinstance(t, str) else (t[0], freeze(t[1]), freeze(t[2]))

@lru_cache(maxsize=65536)
def names(t):
    if isinstance(t, str):
        return frozenset() if t == "1" else frozenset([t])
    return names(t[1]) | names(t[2])

@lru_cache(maxsize=65536)
def ops(t):
    return 0 if isinstance(t, str) else 1 + ops(t[1]) + ops(t[2])

@lru_cache(maxsize=65536)
def show(t):
    if isinstance(t, str):
        return t
    return "(" + show(t[1]) + " " + t[0] + " " + show(t[2]) + ")"

def parts(op, t):
    if isinstance(t, str) or t[0] != op:
        return [t]
    return parts(op, t[1]) + parts(op, t[2])

def make(op, a, b):
    if op in ("+", "*"):
        items = sorted(parts(op, a) + parts(op, b), key=show)
        t = items[0]
        for x in items[1:]:
            t = (op, t, x)
        return t
    if op not in ("/", "-"):
        raise ValueError(op)
    return op, a, b

def divide(a, b):
    return a * (b / np.maximum(b * b, EPS**2))

def evaluate(t, inputs, memo=None):
    if isinstance(t, str):
        return 1.0 if t == "1" else inputs[t]
    if memo is not None and t in memo:
        return memo[t]
    op, a, b = t
    x = evaluate(a, inputs, memo)
    y = evaluate(b, inputs, memo)
    if op == "+":
        return x + y
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "/":
        return divide(x, y)
    raise ValueError(op)

def clear():
    for f in (show, names, ops):
        f.cache_clear()

def basis(X, y, env, pcs, family):
    cols = [np.ones(len(y)), X[:, :25]]
    for grp in (env, family):
        u = np.unique(grp)
        if len(u) > 1:
            cols.append((grp[:, None] == u[1:]).astype(float))
    if pcs.shape[1]:
        cols.append(pcs)
    return orth(np.column_stack(cols), rcond=1e-9)

def support(t, genes, W):
    ids = [genes[x] for x in names(t) if x in genes]
    return max((float(W[i, j]) for i, j in combinations(ids, 2)), default=0.0)

def arity_rank(scored, limits, max_same=2):
    slots = [0] * 4
    same = {}
    result = []
    for t in sorted(scored, key=lambda x: (-round(scored[x], 12), ops(x), show(x))):
        group = names(t)
        n = len(group)
        if slots[n] >= limits[n - 1] or same.get(group, 0) >= max_same:
            continue
        slots[n] += 1
        same[group] = same.get(group, 0) + 1
        result.append(t)
    return result

def grammar(vocabulary, inputs, genes, W, q, r, y):
    leaves = sorted(vocabulary)
    seen = set()
    history = {}
    stored = {}
    trace = []

    def score(proposals):
        pool = {}
        batch = []

        def run():
            if not batch:
                return

            z = np.stack([evaluate(t, inputs, stored) for t in batch])
            mag = np.einsum("ij,ij->i", z, z)
            proj = z @ q
            den = mag - np.einsum("ij,ij->i", proj, proj)
            merit = np.abs(z @ r) / np.sqrt(np.maximum(den, 1.0e-20))
            for j, t in enumerate(batch):
                if den[j] <= max(1e-10, 1.0e-9 * mag[j]) or not np.isfinite(merit[j]):
                    continue
                pool[t] = float(merit[j]) * (1.0 + 0.15 * support(t, genes, W)) / (1.0 + 0.12 * (ops(t) - 1))
            batch.clear()

        for t in proposals:
            if t in seen:
                continue
            seen.add(t)
            if ops(t) > MAX_OPS or len(names(t)) > MAX_VARS or not any(x in genes for x in names(t)):
                continue
            batch.append(t)
            if len(batch) == 96:
                run()
        run()
        trace.append(dict(proposed=len(seen), valid=len(pool)))
        for t, s in pool.items():
            if t[0] in ("*", "/"):
                history[t] = s
        return pool

    def seeds():
        for a in leaves:
            yield make("/", "1", a)
        for a, b in combinations_with_replacement(leaves, 2):
            yield make("*", a, b)
            if a != b:
                yield make("/", a, b)
                yield make("/", b, a)
        for a, b, c in combinations(leaves, 3):
            yield make("*", make("*", a, b), c)

    frontier = score(seeds())

    strength = {a: abs(np.dot(inputs[a], y)) / max(np.linalg.norm(inputs[a]), 1.0e-9) for a in leaves}
    bridges = [make("+", "1", make("*", a, a)) for a in leaves]
    bridges.extend(make("+", "1", a) for a in leaves)
    contacts = sorted(
        combinations(leaves, 2),
        key=lambda p: (
            -(strength[p[0]] + strength[p[1]]) * (1.0 + 0.15 * support(make("*", *p), genes, W)),
            p,
        ),
    )
    bridges.extend(make(op, a, b) for a, b in contacts[:18] for op in ["+", "-"])

    def expand(active, partners):
        for a in active:
            for b in partners:
                if a == b or ops(a) + ops(b) + 1 > MAX_OPS or len(names(a) | names(b)) > MAX_VARS:
                    continue
                if b != "1":
                    yield make("*", a, b)
                    yield make("/", a, b)
                yield make("/", b, a)
                if ops(a) + ops(b) + 1 < MAX_OPS:
                    yield make("+", a, b)
                    yield make("-", a, b)
                    yield make("-", b, a)

    for step in range(4):
        viable = {t: s for t, s in frontier.items() if ops(t) < MAX_OPS}
        active = arity_rank(viable, [12, 24, 18])
        if not step:
            active.extend(bridges)
        extra = arity_rank({t: s for t, s in history.items() if ops(t) <= 2}, [4, 8, 0])
        if not active:
            break
        for t in active + extra:
            if t not in stored:
                stored[t] = evaluate(t, inputs, stored)
        partners = leaves + ["1"] + extra
        frontier = score(expand(active, partners))

    chosen = []
    for n, limit in [(1, 16), (2, 80), (3, 96)]:
        entries = {t: s for t, s in history.items() if len(names(t)) == n}
        short = {t: s for t, s in entries.items() if ops(t) <= max(1, n - 1)}
        simple = arity_rank(short, [limit // 4] * 3, 1)
        used = {}
        for t in simple + arity_rank(entries, [limit * 2] * 3, 3):
            if sum(used.values()) >= limit:
                break
            if t in chosen or used.get(names(t), 0) >= 3:
                continue
            chosen.append(t)
            used[names(t)] = used.get(names(t), 0) + 1
    return chosen, trace

def search(z, y, env, family, pcs, labels, W, seed):
    rng = np.random.default_rng(seed)
    ix = np.sort(rng.choice(len(y), 4096, replace=False)) if len(y) > 4096 else np.arange(len(y))
    X = z[ix]
    q = basis(X, y[ix], env[ix], pcs[ix], family[ix])
    r = y[ix] - q @ (q.T @ y[ix])
    r /= max(np.linalg.norm(r), 1.0e-12)
    centred = y[ix] - y[ix].mean()
    data = {a: np.ascontiguousarray(X[:, j]) for j, a in enumerate(labels)}
    return grammar(labels, data, dict(zip(labels[:25], range(25))), W, q, r, centred)

def mixed(t):
    v = sorted(names(t))
    if len(v) != 3:
        return 0.0
    rng = np.random.default_rng(SEED + 137)
    ends = rng.uniform(-1.65, 1.65, (3, 2, 16))
    vals = np.stack(
        [
            evaluate(t, {name: ends[j, b] for j, (name, b) in enumerate(zip(v, bits))})
            for bits in product(range(2), repeat=3)
        ]
    )
    signs = np.array([(-1.0) ** sum(b) for b in product(range(2), repeat=3)])
    return float(np.linalg.norm(signs @ vals) / max(1.0e-10, np.linalg.norm(vals)))

def diagnostics(t, z, labels, q):
    x = {a: z[:, j] for j, a in enumerate(labels)}
    result = dict(mixed=mixed(t), remaining=None)
    divs = []

    def collect(node):
        if isinstance(node, str):
            return
        op, a, b = node
        if op == "/":
            divs.append(float(np.mean(np.abs(evaluate(b, x)) < EPS)))
        collect(a)
        collect(b)

    collect(t)
    result["max_protected_fraction"] = max(divs, default=0.0)
    if len(names(t)) != 3:
        return result
    cols = []
    vs = sorted(names(t))
    for a in vs:
        cols.extend([x[a] ** 2, np.broadcast_to(evaluate(t, {**x, a: np.zeros(len(z))}), len(z))])
    for a, b in combinations(vs, 2):
        cols.extend(x[a] ** i * x[b] ** j for i, j in product([1, 2], repeat=2))
    val = evaluate(t, x)
    add = np.column_stack(cols)
    add -= q @ (q.T @ add)

    add = add[:, np.linalg.norm(add, axis=0) > 1.0e-7]
    other = orth(add, rcond=1.0e-8)
    v = val - q @ (q.T @ val)
    residual = v - other @ (other.T @ v)
    result["remaining"] = float(np.std(residual) / max(1.0e-10, np.std(val)))
    return result
