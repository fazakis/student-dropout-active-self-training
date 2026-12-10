"""Use pooled out-of-fold predictions for tables and paired fold scores for tests."""

from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = PROJECT / "generated"


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return out


def signed_rank(d):
    # Exact sign randomization, including ties in the nonzero ranks.
    d = np.round(d, 8)
    d = d[d != 0]
    if not len(d):
        return 1.0
    r = rankdata(abs(d))
    obs = abs(np.dot(r, np.sign(d)))
    return np.mean(
        np.abs(np.asarray(list(product((-1, 1), repeat=len(r)))) @ r) >= obs - 1e-10
    )


def analyse():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(PROJECT / "results/fold_results.csv")
    keys = ["dataset", "id", "kind", "learner", "rep", "budget"]
    g = d.groupby(keys + ["repeat"])[["tp", "fp", "fn"]].sum()
    f = 200 * g.tp / (2 * g.tp + g.fp + g.fn)
    summary = f.groupby(keys).agg(["mean", "std"]).reset_index()
    summary.to_csv(OUT / "pooled_f1.csv", index=False)
    m = summary.query("kind!='SUP'").copy()
    m["rank"] = m.groupby(["dataset", "budget"])["mean"].rank(ascending=False)
    ranks = m.pivot_table(index="id", columns="dataset", values="rank")
    ranks["equal_dataset"] = ranks.mean(axis=1)
    ranks["overall"] = m.groupby("id")["rank"].mean()
    ranks.sort_values("overall").to_csv(OUT / "ranks.csv")
    # Requested inferential tests use the published two-decimal precision.
    wide = m.pivot(index=["dataset", "budget"], columns="id", values="mean").round(2)
    assert wide.shape == (13, 18)
    k = wide.shape[1]
    n = len(wide)
    chi = stats.friedmanchisquare(*wide.T.to_numpy()).statistic
    F = (n - 1) * chi / (n * (k - 1) - chi)
    best = wide.rank(axis=1, ascending=False).mean().idxmin()
    pd.Series(
        dict(
            friedman=chi,
            iman_davenport=F,
            df1=k - 1,
            df2=(k - 1) * (n - 1),
            p=stats.f.sf(F, k - 1, (k - 1) * (n - 1)),
            best=best,
        )
    ).to_json(OUT / "omnibus.json")
    post = pd.DataFrame(
        [
            {"reference": best, "other": i, "p": signed_rank(wide[best] - wide[i])}
            for i in wide
            if i != best
        ]
    )
    post["holm"] = holm(post.p)
    post.to_csv(OUT / "posthoc.csv", index=False)
    contrasts = []

    def pair(lhs, rhs, remove_first=False):
        delta = wide[lhs] - wide[rhs]
        if remove_first:
            delta = delta.groupby(level=0, group_keys=False).apply(lambda s: s.iloc[1:])
        contrasts.append(
            dict(
                lhs=lhs,
                rhs=rhs,
                n=len(delta),
                mean_difference=delta.mean(),
                p=signed_rank(delta),
            )
        )

    for learner, rep in product(["LR", "RF", "CatBoost"], ["O", "D"]):
        for kind in ["AL", "ST"]:
            pair(f"AL-ST__{learner}__{rep}", f"{kind}__{learner}__{rep}", kind == "ST")
    for kind, lr in product(["ST", "AL", "AL-ST"], ["LR", "RF", "CatBoost"]):
        pair(f"{kind}__{lr}__D", f"{kind}__{lr}__O")
    t = pd.DataFrame(contrasts)
    t["holm"] = holm(t.p)
    t.to_csv(OUT / "contrasts.csv", index=False)
    baselines = summary.query("kind=='SUP' and budget==100").set_index(
        ["dataset", "learner", "rep"]
    )["mean"]
    targets = []
    tests = []
    for (ds, kind, lr, rep), cell in m.groupby(["dataset", "kind", "learner", "rep"]):
        target = baselines[ds, lr, rep] * 0.99
        hit = cell[cell["mean"] >= target].budget.min()
        targets.append(
            dict(
                dataset=ds,
                kind=kind,
                learner=lr,
                rep=rep,
                target=target,
                first_budget=hit,
            )
        )
        fold = d[(d.dataset == ds) & (d.learner == lr) & (d.rep == rep)].set_index(
            ["repeat", "fold"]
        )
        for b in cell.budget:
            lhs = fold[(fold.kind == kind) & (fold.budget == b)].sort_index()
            rhs = fold[(fold.kind == "SUP") & (fold.budget == 100)].sort_index()
            for reference, other in [
                ("full", rhs),
                (
                    "passive",
                    fold[(fold.kind == "SUP") & (fold.budget == b)].sort_index(),
                ),
            ]:
                diff = 100 * (lhs.f1_dropout - other.f1_dropout)
                assert len(diff) == 15
                se = diff.std() * np.sqrt(
                    1 / len(diff) + (lhs.n_test / lhs.n_train).mean()
                )
                p = (
                    2 * stats.t.sf(abs(diff.mean() / se), len(diff) - 1)
                    if se
                    else float(not diff.mean())
                )
                tests.append(
                    dict(
                        dataset=ds,
                        kind=kind,
                        learner=lr,
                        rep=rep,
                        budget=b,
                        reference=reference,
                        difference=diff.mean(),
                        se=se,
                        p=p,
                    )
                )
    pd.DataFrame(targets).to_csv(OUT / "label_savings_99.csv", index=False)
    t = pd.DataFrame(tests)
    t["holm"] = t.groupby("reference").p.transform(holm)
    first = t[
        (t.reference == "passive")
        & (t.kind == "ST")
        & (t.budget == t.dataset.map({"Portugal": 10, "OULAD": 10, "XuetangX": 0.1}))
    ].copy()
    first["holm_first"] = holm(first.p)
    first.to_csv(OUT / "first_budget_tests.csv", index=False)
    t.to_csv(OUT / "corrected_fold_tests.csv", index=False)
    den = np.sqrt(
        (d.tp + d.fp) * (d.tp + d.fn).astype(float) * (d.tn + d.fp) * (d.tn + d.fn)
    )
    d["mcc"] = np.divide(
        d.tp.astype(float) * d.tn - d.fp.astype(float) * d.fn,
        den,
        out=np.zeros(len(d)),
        where=den > 0,
    )
    d.groupby(keys)[
        ["roc_auc", "average_precision", "balanced_accuracy", "mcc"]
    ].mean().to_csv(OUT / "additional_metrics.csv")
    d.groupby(["dataset", "budget"]).n_labels.agg(["min", "max"]).to_csv(
        OUT / "label_counts.csv"
    )

    pr = pd.read_csv(PROJECT / "results/fold_pr_auc.csv")
    pr_mean = pr.groupby(["dataset", "id", "budget"]).pr_auc.mean()
    metrics = pd.read_csv(OUT / "additional_metrics.csv").join(
        pr_mean, on=["dataset", "id", "budget"]
    )
    assert not metrics.pr_auc.isna().any()
    metrics.to_csv(OUT / "metrics_with_pr.csv", index=False)
    query = pd.read_csv(PROJECT / "results/fold_query_counts.csv")
    query = (
        query.groupby(["dataset", "kind", "learner", "rep", "budget"])[
            ["n", "positive", "pool", "pool_positive"]
        ]
        .sum()
        .reset_index()
    )
    query["query_share"] = query.positive / query.n
    query["pool_share"] = query.pool_positive / query.pool
    query.to_csv(OUT / "query_mix.csv", index=False)
    pseudo = pd.read_csv(PROJECT / "results/pseudo_fold_counts.csv")
    pseudo = (
        pseudo.groupby(["dataset", "id", "budget"])
        .agg(
            accepted=("accepted", "sum"),
            correct=("correct", "sum"),
            folds=("fold", "count"),
        )
        .reset_index()
    )
    pseudo["accuracy"] = pseudo.correct / pseudo.accepted
    pseudo.to_csv(OUT / "pseudo_quality.csv", index=False)


if __name__ == "__main__":
    analyse()
