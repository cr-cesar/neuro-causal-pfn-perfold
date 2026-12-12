"""S-learner (primary) and DR-learner (secondary) side by side, per trial.

    python -m ncpfold.dr_table \\
        --receptor <out-root>/replica/V1/V1/seed0/primary-singles/replica_results.csv \\
        --genetics <out-root genetics>/replica/V1/V1/seed0/primary-singles/replica_results.csv \\
        --out V1_s_vs_dr.csv

Reads the replica results of one encoder scored with ``ncpfold.score --panel
tabpfn --dr`` on the receptor and the genetics split, and writes one row per
trial (network x split, 32 in all): the evaluation patients, the PEHE of the
fixed estimator as S-learner (``primary``) and of the DR-learner
(``secondary``), each the mean over folds, and their difference. Next to it,
``*_paired.csv`` gives the primary scoring's paired interval
(``neurocausalpfn.eval.paired``) of DR minus S over the 32 trials and over the
16 split means. The S-learner stays the estimator of record in every trial;
this table only reports how far the DR-learner lands from it.
"""
from __future__ import annotations

import argparse
from typing import Dict

PRIMARY_LEARNER = "one"
SECONDARY_LEARNER = "dr"


def side_by_side(results_by_split: Dict[str, "object"], classifier: str = "tabpfn",
                 metric: str = "pehe_paper"):
    import pandas as pd

    rows = []
    for split, res in results_by_split.items():
        res = res[res["classifier"] == classifier]
        s = res[res["learner"] == PRIMARY_LEARNER]
        d = res[res["learner"] == SECONDARY_LEARNER]
        if s.empty or d.empty:
            raise ValueError(f"{split}: no {classifier} rows for learner "
                             f"{PRIMARY_LEARNER if s.empty else SECONDARY_LEARNER} "
                             "(score with --panel tabpfn --dr)")
        for name, s_def in s.groupby("deficit", sort=False):
            d_def = d[d["deficit"] == name]
            if sorted(d_def["fold"]) != sorted(s_def["fold"]):
                raise ValueError(f"{split}/{name}: S and DR were scored on different folds")
            ps, pd_ = float(s_def[metric].mean()), float(d_def[metric].mean())
            rows.append({"split": split, "deficit": name, "estimator": classifier,
                         "n_eval": int(s_def["n_test"].sum()), "n_folds": int(len(s_def)),
                         f"{metric}_s_learner_primary": ps,
                         f"{metric}_dr_learner_secondary": pd_,
                         "dr_minus_s": pd_ - ps})
    return pd.DataFrame(rows)


def paired(table, metric: str = "pehe_paper"):
    import pandas as pd

    from neurocausalpfn.eval.paired import paired_summary, split_mean

    a, b = f"{metric}_dr_learner_secondary", f"{metric}_s_learner_primary"
    key = table["split"].astype(str) + "|" + table["deficit"].astype(str)
    out = []
    for over, sa, sb in (("trials", pd.Series(table[a].to_numpy(), index=key),
                          pd.Series(table[b].to_numpy(), index=key)),
                         ("split_mean", split_mean(table, a), split_mean(table, b))):
        try:
            s = paired_summary(sa, sb, "DR-learner (secondary)", "S-learner (primary)")
        except ValueError as e:
            s = {"label_a": "DR-learner (secondary)", "label_b": "S-learner (primary)", "error": str(e)}
        out.append({"analysis": "secondary: DR-learner", "over": over, "metric": metric, **s})
    return pd.DataFrame(out)


def main(argv=None):
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--receptor", required=True, help="replica_results.csv of the receptor split")
    ap.add_argument("--genetics", required=True, help="replica_results.csv of the genetics split")
    ap.add_argument("--classifier", default="tabpfn")
    ap.add_argument("--metric", default="pehe_paper")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    table = side_by_side({"receptor": pd.read_csv(args.receptor),
                          "genetics": pd.read_csv(args.genetics)}, args.classifier, args.metric)
    table.insert(0, "analysis", "S-learner primary; DR-learner secondary")
    table.to_csv(args.out, index=False)
    p = paired(table, args.metric)
    p.to_csv(args.out.replace(".csv", "_paired.csv"), index=False)
    print(table.round(3).to_string(index=False))
    print(p.round(4).to_string(index=False))
    return table, p


if __name__ == "__main__":
    main()
