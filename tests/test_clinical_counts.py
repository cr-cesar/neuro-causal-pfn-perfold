"""Counts for the clinical baseline's keep rule (12 Dec), on synthetic tables:
per-trial counts on the validation images only, and the SOOP summary."""
import numpy as np
import pandas as pd

from ncpfold import clinical_counts as cc
from neurocausalpfn.prior import giles_replica as gr


def test_trial_counts_use_validation_images_only():
    n = 10
    labels = pd.DataFrame({"filename": [f"m{i}.nii.gz" for i in range(n)]})
    for name in gr.DEFICIT_NAMES:
        labels[f"{name}_W0"] = [1, 0] * 5
        labels[f"{name}_W1"] = [0, 1] * 4 + [0, 0]
    C = np.full((n, 3), 1.0)
    C[1, 1] = np.nan                    # lacks age
    C[2, 0] = np.nan                    # lacks NIHSS
    val = np.array([True] * 6 + [False] * 4)
    rows = cc.trial_counts(C, labels, val, "receptor")
    assert len(rows) == 16
    r = rows[0]
    assert r["enrolled"] == 6 and r["nihss"] == 5 and r["nihss+age"] == 4 and r["nihss+age+sex"] == 4


def test_soop_counts(tmp_path):
    p = tmp_path / "participants.tsv"
    p.write_text("participant_id\tsex\tage\trace\tacuteischaemicstroke\tpriorstroke\tbmi\tnihss\t"
                 "gs_rankin_6isdeath\tetiology\n"
                 "sub-1\tM\t70\tn/a\t1\t0\tn/a\t4\t2\tn/a\n"
                 "sub-2\tF\tn/a\tn/a\t1\t0\tn/a\t10\t4\tn/a\n"
                 "sub-3\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\tn/a\n"
                 "sub-4\tn/a\t80\tn/a\t1\tn/a\tn/a\t7\tn/a\tn/a\n"
                 "sub-5\tF\t60\tn/a\t1\t0\tn/a\tn/a\t1\tn/a\n")
    s = cc.soop_counts(str(p))
    assert s["rows"] == 5 and s["with_clinical_data"] == 4 and s["with_nihss"] == 3
    assert s["with_nihss_lacking_age"] == 1 and s["with_nihss_lacking_sex"] == 1
    assert s["kept"] == {"nihss": 3, "nihss+age": 2, "nihss+sex": 2, "nihss+age+sex": 1}
    v = s["missingness_vs_outcome"]
    assert v["age_missing"] == {"n": 1, "rankin_recorded": 1, "rankin_median": 4.0, "rankin_3_to_6": 1}
    assert v["sex_missing"]["rankin_recorded"] == 0
