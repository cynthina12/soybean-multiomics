import json
from pathlib import Path
import pandas as pd

import sys
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import WORK
base = WORK / "v4"
res = base / "results"
compare = res / "comparison"
traits = dict(
    OIL="含油量",
    PROTEIN="蛋白质",
    OLEIC="油酸",
    SEEDWEIGHT="百粒重",
    YIELD="产量",
    HEIGHT="株高",
    MATDATE="成熟期",
    FLOWERDATE="开花期",
)
contexts = dict(all="全局", seed="种子", flower="花", shoot="茎尖")
protocols = dict(
    S1_RIL="SoyNAM 留品系", S2_Family="SoyNAM 留家系", S3_UnseenYear="SoyNAM 留 2013 年", G="GRIN 留材料"
)
tables = {}

def task(name, metrics):
    tables[name] = {"metrics": metrics, "groups": {}}
    return tables[name]["groups"]

def cell(d, group, trait, method, version, values):
    entries = d.setdefault(group, {}).setdefault(trait, {}).setdefault(method, {"v3": {}, "v4": {}})
    data = {k: round(float(x), 9) for k, x in values.items() if pd.notna(x)}
    for v in ("v3", "v4") if version == "shared" else [version]:
        entries[v].update(data)

def graph_data():
    names = dict(
        bulk_only="Bulk RNA",
        sc_only="单细胞 RNA",
        ppi_only="PPI",
        epi_only="染色质",
        dap_only="SoyDAP",
        equal="等权融合",
        snf="SNF",
        legacy_adaptive="原自适应融合",
        mpac="MPAC",
        hcaf_base="HCAF 基础图",
    )
    specs = [
        (
            "1 · 通路成员恢复",
            "1_pathway",
            "all",
            dict(
                auroc_matched="度匹配 AUROC",
                ap="平均精度 AP",
                ndcg20="nDCG@20",
                first_rr="首个命中 MRR",
                recall20="Recall@20",
                recall50="Recall@50",
                hit50="前 50 至少一项命中率",
                reachable="可达比例",
            ),
        ),
        (
            "1 · 种子多组学",
            "2_seed_multiomics",
            "seed",
            dict(mean_r_cond_centred="条件内表达相关", mean_r="表达相关", metabolome_sig_cosine="代谢谱余弦"),
        ),
        (
            "1 · 跨版本表达",
            "3_libault_14tissue",
            "all",
            dict(mean_r="表达相关", frac_r_gt_0_5="表达相关超过 0.5 的比例"),
        ),
        (
            "1 · 盐胁迫关联",
            "4_salt_crossomics",
            "seed",
            dict(auroc="AUROC", top10pct_enrichment="前 10% 富集倍数"),
        ),
    ]
    for name, stem, default, m in specs:
        groups = task(name, m)
        df = pd.read_csv(res / f"m1_benchmark{stem}.csv").set_index("graph")
        old = pd.read_csv(base.parent / "v3/results" / f"m1_benchmark{stem}.csv").set_index("graph")
        assert len(df) == 18 and len(old) == 14
        ex = stem.startswith(("2_", "3_"))
        if ex:
            tag = "seed" if default == "seed" else "atlas"
            expr = pd.read_csv(compare / f"expression_{tag}.csv").set_index("graph")
        for ctx in sorted(contexts, key=lambda x: x != default):
            group = contexts[ctx]

            def save(label, ver, frame, index):
                cell(groups, group, "全部", label, ver, frame.loc[index, list(m)].to_dict())

            if ex:
                save("HCAF 共表达排序", "v4", expr, "expression__" + ctx)
            for v, ind in [("v3", "v3_hcaf__"), ("v4", "hcaf__")]:
                save("HCAF 功能图", v, df, ind + ctx)
            for code, label in names.items():
                ix = code + "__all"
                save(label, "v4", df, ix)

                save(label, "v3", df, ix)

def ranking_data():
    df = pd.read_csv(compare / "ranking_per_trait.csv")
    names = dict(
        LD_TCR="LD-TCR",
        LD_TCR_Set="LD-TCR-Set",
        Standard_RWR_Set="RWR-Set",
        RWR="RWR",
        Window20kb="±20 kb 窗口",
        HCAF_z="锚定 Z",
        Nearest="最近基因",
        MeanAbsZ="平均绝对 Z",
        ORA_loose_1e2="ORA 0.01",
        ORA_mod_1e3="ORA 0.001",
        ORA_strict_1e5="ORA 0.00001",
        WeightedKS="加权 KS",
        CompetitiveMeanZ="竞争均值 Z",
    )
    for target, title in [("gene", "2 · 基因优先级"), ("set", "2 · 功能集排序")]:
        m = dict(
            expected_hits20="前 20 命中总数",
            hit20="前 20 命中性状数",
            ndcg20="nDCG@20",
            ap="平均精度 AP",
            auc="AUROC",
            first_rr="首个命中倒数排名",
            recall20="Recall@20",
            recall50="Recall@50",
            expected_hits50="前 50 命中总数",
        )
        if target == "gene":
            m.update(n_ld_leads="前 20 的 LD 组数")
        groups = task(title, m)
        for pop, rows in df[df.target == target].groupby("population"):
            for tr, t in [("合计及均值", rows)] + [(traits[k], a) for k, a in rows.groupby("trait")]:
                for method in sorted(t.method.unique(), key=lambda x: ("LD_TCR" not in x, x)):
                    if method.startswith("trial_"):
                        continue
                    ver, key = (
                        method.split("_", 1) if method.startswith(("v3_", "v4_")) else ("shared", method)
                    )
                    rows_m = t[t.method == method]
                    items = {
                        k: rows_m[k].sum()
                        if k in ("hit20", "expected_hits20", "expected_hits50")
                        else rows_m[k].mean()
                        for k in m
                    }
                    cell(groups, pop, tr, names[key], ver, items)
    groups = task(
        "2 · 峰区内定位",
        dict(
            top10="局部前 10 命中数",
            top3="局部前 3 命中数",
            first="局部第一命中数",
            rr="局部平均倒数排名",
            median="局部中位名次",
        ),
    )
    for _, row in (
        pd.read_csv(compare / "local_summary.csv")
        .sort_values("method", key=lambda s: ~s.str.contains("LD_TCR"))
        .iterrows()
    ):
        method = row.method
        if method == "direct_local":
            continue
        ver, key = method.split("_", 1) if method.startswith(("v3_", "v4_")) else ("shared", method)
        cell(groups, row.population, "全部", names[key], ver, row.drop(["method", "population"]).to_dict())

def model_data():
    groups = task(
        "3 · 方程重现性", dict(exact_gene_jaccard="基因 Jaccard", one_to_one_500kb="±500 kb 一对一 Jaccard")
    )
    for version in ["v3", "v4"]:
        df = pd.read_csv(base.parent / version / "analysis/selection_overlap.csv")
        for key, name in protocols.items():
            d = df[df.protocol == key]
            if d.empty:
                continue
            for tr, t in [("性状均值", d)] + [(traits[k], a) for k, a in d.groupby("trait")]:
                for phase, g in t.groupby("phase"):
                    cell(
                        groups,
                        name,
                        tr,
                        "候选基因" if phase == "pool" else "方程中的基因",
                        version,
                        g.mean(numeric_only=True).to_dict(),
                    )
    m = dict(fold_mean_r_within_env="折均环境内相关", r2="折外 R²", mean_n_terms="平均显式项数")
    groups = task("3 · 留出检验", m)
    names = dict(
        SymGxE="SymG×E",
        RuleFit_Compact="RuleFit",
        GBLUP="GBLUP",
        GBLUP_Env="GBLUP 加环境校正",
        ReactionNorm_GxE="两阶段反应规范",
        LightGBM="LightGBM",
        Unconstrained_Lasso_GxE="交互 Lasso",
        Unconstrained_Lasso_GxG="交互 Lasso",
    )
    names["Poly+SymGxE"] = "Poly+SymG×E"
    df = pd.read_csv(compare / "validation_per_trait.csv")
    assert df[df.model == "GBLUP_Env"].shape[0] == 21
    for prot, name in protocols.items():
        d = df[df.protocol == prot]
        for tr, t in [("性状均值", d)] + [(traits[k], a) for k, a in d.groupby("trait")]:
            for model in sorted(t.model.unique(), key=lambda x: ("SymGxE" not in x, x)):
                for v, g in t[t.model == model].groupby("version"):
                    cell(groups, name, tr, names[model], v, g[list(m)].mean().to_dict())

if __name__ == "__main__":
    graph_data()
    ranking_data()
    model_data()
    text = json.dumps(tables, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    assert len(text.encode()) < 950000 and "</" not in text
    (compare / "metrics.json").write_text(text)
    print(len(tables), "tasks", len(text.encode()), "bytes")
