import numpy as np
import pandas as pd
from scipy import linalg
from v4.common.config import ART, SEED

def env_centre(values, group):
    keys, codes, count = np.unique(group, return_inverse=True, return_counts=True)
    codes = codes.ravel()
    arr = values.copy()
    if arr.ndim == 1:
        return arr - (np.bincount(codes, weights=arr) / count)[codes]
    for i in range(len(keys)):
        loc = codes == i
        arr[loc] -= arr[loc].mean(axis=0)
    return arr

def offsets(model, E, adjusted, column_names):
    e, code, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    mean = np.bincount(code.ravel(), weights=adjusted) / cnt
    global_mean = float(adjusted.mean())
    ex = (E - model.e_means_) / model.e_stds_
    beta = np.linalg.solve(
        ex.T @ ex + len(E) * model.weather_penalty_ * np.eye(E.shape[1]), ex.T @ (adjusted - global_mean)
    )
    model.intercept_ = global_mean
    model.env_betas_ = beta

    trials = pd.read_csv(ART / "soynam/env_weather.csv")
    trx = trials[column_names].to_numpy(float)
    all_sites = trials.site_code.to_numpy(str)
    assert len(np.unique(trx, axis=0)) == len(trx)
    ix = {tuple(row): i for i, row in enumerate(trx)}
    it = np.array([ix[tuple(x)] for x in e])
    ref_sites = all_sites[it]
    lookup = {a: i for i, a in enumerate(it)}
    table = []
    for j, x in enumerate(trx):
        weather = float(global_mean + (x - model.e_means_) / model.e_stds_ @ beta)
        if j in lookup:
            target = mean[lookup[j]]
            known = True
        else:
            site = ref_sites == all_sites[j]
            m = site.sum()

            a = len(e) / (len(e) + 2 * E.shape[1])
            projected = global_mean + a * (np.clip(weather, mean.min(), mean.max()) - global_mean)
            target = (2 * projected + mean[site].sum()) / (2 + m)
            known = False
        table.append(
            dict(
                weather=x.tolist(),
                site=str(all_sites[j]),
                env=str(trials.Env.iloc[j]),
                observed_in_training=known,
                offset=float(target - weather),
            )
        )
    return table

def resolve_offsets(E, table):
    if not table:
        return np.zeros(len(E))
    u, inv = np.unique(E, axis=0, return_inverse=True)
    values = {tuple(k["weather"]): k["offset"] for k in table}
    return np.array([values.get(tuple(x), 0.0) for x in u])[inv.ravel()]

def shrinkage(K, ril, groups, env, y, C, protocol):
    if not C.shape[1]:
        return 0.0, []
    rng = np.random.default_rng(SEED)
    rows = np.arange(len(y))
    if protocol == "G" and len(y) > 3600:
        rows = np.sort(rng.choice(rows, 3600, replace=False))
    k = groups[rows]
    labels = np.unique(k)
    rng.shuffle(labels)
    groups_of_labels = np.array_split(labels, min(3, len(labels)))
    estimates = []
    for withheld in groups_of_labels:
        mask = np.isin(k, withheld)
        tr, te = rows[~mask], rows[mask]
        if not len(tr) or not len(te):
            continue
        u, inv = np.unique(ril[tr], return_inverse=True)
        v, te_inv = np.unique(ril[te], return_inverse=True)
        mat = K[np.ix_(u, u)].astype("d")

        mat.flat[:: len(u) + 1] += 0.75
        ct = env_centre(C[tr], env[tr])
        yt = env_centre(y[tr], env[tr])
        b = linalg.lstsq(ct, yt, cond=1e-7)[0]
        cnt = np.bincount(inv)
        target = np.column_stack([np.bincount(inv, weights=x) / cnt for x in [yt, ct @ b]])
        alpha = linalg.solve(mat, target, assume_a="pos", overwrite_a=True, check_finite=False)
        fit = (K[np.ix_(v, u)] @ alpha)[te_inv]
        baseline = env_centre(fit[:, 0], env[te])
        inc = env_centre(C[te] @ b - fit[:, 1], env[te])
        obs = env_centre(y[te], env[te])
        estimates.append([float(inc @ (obs - baseline)), float(inc @ inc)])
    numer, denom = np.sum(estimates, axis=0)
    return float(np.clip(numer / max(denom, 1e-12), 0.0, 1.0)), estimates
