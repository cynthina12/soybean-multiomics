from __future__ import annotations

import json

import numpy as np

FORMAT = "SymGxE.explicit.v4"

def _annotation(annot, gene, trait):
    a = dict(annot.annotate(int(gene), trait=trait))
    if a.get("dist_kb") is not None and not np.isfinite(a["dist_kb"]):
        a["dist_kb"] = None
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in a.items()}

def _dosage_spec(anchor, gene, z, means):
    start, end = anchor.indptr[gene : gene + 2]
    ix = anchor.indices[start:end]
    weights = anchor.data[start:end].astype(np.float64) * np.maximum(np.abs(z[ix]), 0.25)
    if len(ix) > 3:
        order = np.argsort(-weights)[:3]
        ix, weights = ix[order], weights[order]
    weights = weights / max(float(weights.sum()), 1e-12)
    return [
        dict(column=int(i), weight=float(w), flip=bool(z[i] < 0), impute=float(means[i]))
        for i, w in zip(ix, weights, strict=True)
    ]

def _signed(value):
    return ("- " if value < 0 else "+ ") + repr(abs(float(value)))

def export_equation(sym, annot, trait, env_names, genes, W_anchor, snp_z, impute_means):
    names = [] if env_names is None else list(map(str, env_names))
    genes = list(map(int, genes))
    anchor = W_anchor.tocsc(copy=False)
    z = np.asarray(snp_z)
    means = np.asarray(impute_means)
    if z.shape != (anchor.shape[0],) or means.shape != z.shape:
        raise ValueError("snp_z and impute_means must follow all original marker columns")
    if len(genes) != len(sym.g_means_) or len(set(genes)) != len(genes):
        raise ValueError("genes must match the fitted dosage matrix in column order")
    if len(names) != len(sym.env_betas_) or len(set(names)) != len(names):
        raise ValueError("env_names must match the fitted weather matrix in column order")
    dosages = [
        dict(
            gene_idx=g,
            gene=str(annot.annotate(g, trait=trait)["gene"]),
            mean=float(sym.g_means_[i]),
            markers=_dosage_spec(anchor, g, z, means),
        )
        for i, g in enumerate(genes)
    ]
    env = [
        dict(name=name, mean=float(sym.e_means_[i]), std=float(sym.e_stds_[i]), coef=float(sym.env_betas_[i]))
        for i, name in enumerate(names)
    ]
    parts = [repr(float(sym.intercept_))]
    for e in env:
        parts.append(f"{_signed(e['coef'])}*ez[{e['name']}]")

    lookup = getattr(sym, "env_offsets_", [])
    if lookup:
        parts.append("+ 1.0*offset[trial]")
    records = []
    for t in sym.terms_:
        kind, i = t["kind"], int(t["i"])
        if int(t["gene_i_idx"]) != genes[i]:
            raise ValueError("Selected gene order does not match fitted terms")
        ai = _annotation(annot, genes[i], trait)
        rec = dict(
            kind=kind,
            coef=float(t["coef"]),
            i=i,
            gene_i=ai,
            stab=float(t["stab_prob"]),
            hcaf_sup=float(t["hcaf_sup"]),
        )

        if "t_stat" in t:
            rec["t_stat"] = float(t["t_stat"]) if np.isfinite(t["t_stat"]) else None
        expr = f"{_signed(t['coef'])}*gc[{ai['gene']}]"
        if kind == "gxg":
            j = int(t["j"])
            if int(t["gene_j_idx"]) != genes[j]:
                raise ValueError("Selected gene order does not match fitted interaction")
            aj = _annotation(annot, genes[j], trait)
            rec.update(j=j, gene_j=aj)
            expr += f"*gc[{aj['gene']}]"
        elif kind == "gxe":
            k = int(t["e"])
            rec.update(e=k, env=names[k])
            expr += f"*ez[{names[k]}]"
        elif kind != "main":
            raise ValueError(f"Unknown term type: {kind}")
        parts.append(expr)
        rec["expr"] = expr
        records.append(rec)
    eq = dict(
        format=FORMAT,
        trait=str(trait),
        equation=" ".join(parts),
        definitions={
            "gc": "Weighted marker dosage minus the training dosage mean. Impute first, then flip using 2 - dosage if indicated.",
            "ez": "(Raw weather value - training mean) / training standard deviation.",
            "columns": "Zero-based marker indices in original genotype order. Weather columns follow environment order.",
            "annotation": "An asterisk in a gene label indicates a nearby locus only. Use the actual gene ID in the equation.",
            "weather_penalty": "Penalty per training record on standardized weather main effects. The intercept is unpenalized.",
            "offset": "Use trial_offsets by raw weather vector, zero if absent. Training trials have fitted residual intercepts. Other listed trials use historical site means and bounded weather extrapolation.",
            "scope": "Explicit SymGxE component only. No residual GBLUP prediction is included.",
        },
        intercept=float(sym.intercept_),
        n_markers=int(anchor.shape[0]),
        weather_penalty=float(getattr(sym, "weather_penalty_", 0.0)),
        trial_offsets=lookup,
        dosages=dosages,
        environment=env,
        terms=records,
        n_genetic_terms=len(records),
        n_main=sum(r["kind"] == "main" for r in records),
        n_gxg=sum(r["kind"] == "gxg" for r in records),
        n_gxe=sum(r["kind"] == "gxe" for r in records),
    )
    return refresh_annotations(eq, annot)

def refresh_annotations(eq, annot):
    hits, exact, nearby = set(), set(), set()
    for rec in eq["terms"]:
        for key in ("i", "j") if rec["kind"] == "gxg" else ("i",):
            spec = eq["dosages"][rec[key]]
            info = _annotation(annot, spec["gene_idx"], eq["trait"])
            if info["gene"] != spec["gene"]:
                raise ValueError("Gene order changed")
            rec["gene_" + key] = info
        for a in (rec["gene_i"], rec.get("gene_j")):
            if not a or not a.get("near_known"):
                continue
            symbol = a["near_known"]
            if a["exact"]:
                hits.add(symbol)
                exact.add(symbol)
            else:
                label = f"{symbol}* ({a['gene']}, {a['dist_kb']} kb)"
                hits.add(label)
                nearby.add(label)
    eq.update(
        known_gene_hits=sorted(hits), exact_gene_hits=sorted(exact), nearby_gene_annotations=sorted(nearby)
    )
    json.dumps(eq, allow_nan=False)
    return eq

def replay_equation(eq, X, E=None):
    if eq.get("format") != FORMAT:
        raise ValueError("A full v4 explicit equation is required")
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != eq["n_markers"]:
        raise ValueError("X must contain the original marker columns")
    n, env = X.shape[0], eq["environment"]
    base = np.full(n, eq["intercept"], dtype=np.float64)
    if env:
        E = np.asarray(E, dtype=np.float64)
        if E.shape != (n, len(env)) or not np.isfinite(E).all():
            raise ValueError("E must contain finite weather values aligned to genotype rows")
        scale = np.array([e["std"] for e in env])
        if not (scale > 0).all():
            raise ValueError("Invalid weather standard deviations")
        ez = (E - [e["mean"] for e in env]) / scale
        base += ez @ np.array([e["coef"] for e in env])
        for record in eq.get("trial_offsets", []):
            base[np.all(E == record["weather"], axis=1)] += record["offset"]
    elif E is not None and np.asarray(E).shape != (n, 0):
        raise ValueError("This equation has no weather terms")

    gc = np.empty((n, len(eq["dosages"])), dtype=np.float64)
    for i, spec in enumerate(eq["dosages"]):
        markers = spec["markers"]
        idx = np.array([m["column"] for m in markers], dtype=int)
        x = X[:, idx].astype(np.float64)
        x = np.where((x == -1) | np.isnan(x), [m["impute"] for m in markers], x)
        if not np.all((x >= 0) & (x <= 2)):
            raise ValueError("Raw SNP dosage must lie in [0,2] or be missing")
        x = np.where(np.array([m["flip"] for m in markers], dtype=bool), 2.0 - x, x)
        gc[:, i] = x @ np.array([m["weight"] for m in markers]) - spec["mean"]
    genetic = np.zeros(n, dtype=np.float64)
    for t in eq["terms"]:
        effect = gc[:, t["i"]]
        if t["kind"] == "gxg":
            effect = effect * gc[:, t["j"]]
        elif t["kind"] == "gxe":
            effect = effect * ez[:, t["e"]]
        elif t["kind"] != "main":
            raise ValueError(f"Unknown term type: {t['kind']}")
        genetic += t["coef"] * effect
    return base + genetic
