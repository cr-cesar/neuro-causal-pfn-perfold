"""``--v10-site`` (28 Dec 2026): the identifiable VAE read on the external maps
with the site set wholly to UCLH or wholly to King's (the sensitivity left open
on the Board, 23 Dec 01:11). Off by default, and then nothing changes."""
import json
import os

import numpy as np
import pytest

from ncpfold import external as ext
from tests.external_harness import make_case
from tests.test_external_siteage import sk_test  # noqa: F401  (a small random forest stands in for TabPFN)


def test_setting_shares():
    sh = {"uclh": 4181 / 6574, "kch": 2393 / 6574}
    assert ext.setting_shares(sh) is sh
    assert ext.setting_shares(sh, "shares") is sh
    assert ext.setting_shares(sh, "uclh") == {"uclh": 1.0, "kch": 0.0}
    assert ext.setting_shares(sh, "kch") == {"uclh": 0.0, "kch": 1.0}
    with pytest.raises(ValueError):
        ext.setting_shares(sh, "both")


def test_latents_of_another_setting_are_not_reused(tmp_path):
    names = ["a.nii.gz", "b.nii.gz"]
    plain, uclh = tmp_path / "plain.npz", tmp_path / "uclh.npz"
    np.savez_compressed(plain, Z=np.zeros((2, 3), np.float32), names=np.array(names), pool_sha1=np.array("d"),
                        checkpoint=np.array("c"))
    np.savez_compressed(uclh, Z=np.zeros((2, 3), np.float32), names=np.array(names), pool_sha1=np.array("d"),
                        checkpoint=np.array("c"), site_setting=np.array("uclh"))
    with np.load(plain) as z:
        assert ext.latents_reusable(z, "d", names)                  # the rule: a file without the key
        assert not ext.latents_reusable(z, "d", names, "uclh")
        assert not ext.latents_reusable(z, "other", names)
    with np.load(uclh) as z:
        assert ext.latents_reusable(z, "d", names, "uclh")
        assert not ext.latents_reusable(z, "d", names, "kch")
        assert not ext.latents_reusable(z, "d", names)


def _run(case, out, sk, **kw):
    return ext.run(rep_dir=case["rep"], pool_tsv=case["pool_tsv"], data_dir=case["data"], atlas_dir="unused",
                   fold_table_csv=case["table"], out=str(out), labels_cache=str(out) + "_lab",
                   panel=[sk], only_panel=True, dr=True, check_n=5, device="cpu", deficits=[1], **kw)


def test_default_writes_nothing_new(tmp_path, monkeypatch, sk_test):
    """The default is the rule: no setting key in any latents file or in the
    record, and no tag on the outputs."""
    case = make_case(tmp_path, monkeypatch)
    out = tmp_path / "read"
    _run(case, out, sk_test)
    for k in range(case["n_folds"]):
        with np.load(out / "latents" / f"fold{k}.npz") as z:
            assert "site_setting" not in z.files
    rec = json.load(open(out / "encode_record.json"))
    assert "site_rule" not in rec                                   # the stand-in reads no site
    assert os.path.exists(out / "ext_sets.csv")
    assert not [p for p in os.listdir(out) if "+site_" in p]


@pytest.mark.parametrize("kw, why", [
    ({"v10_site": "uclh"}, "does not read one"),
    ({"v10_site": "both"}, "must be one of"),
])
def test_refused_for_an_encoder_without_a_site_input(tmp_path, monkeypatch, sk_test, kw, why):
    case = make_case(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match=why):
        _run(case, tmp_path / "read", sk_test, **kw)


@pytest.mark.parametrize("kw, why", [
    ({"latents_from": "earlier"}, "drop --latents-from"),
    ({"site_age_features": "labels.csv"}, "already reads site and age"),
])
def test_refusals_for_the_identifiable_vae(tmp_path, monkeypatch, sk_test, kw, why):
    case = make_case(tmp_path, monkeypatch, eid="V10")
    with pytest.raises(SystemExit, match=why):
        _run(case, tmp_path / "read", sk_test, v10_site="kch", **kw)


def test_one_site_for_every_map(tiny_data, tmp_path, monkeypatch):
    """On a trained identifiable VAE: under ``uclh`` every map with an age is
    the "as UCLH" encoding, under ``kch`` the "as King's" one; a map without
    an age keeps the missing-age encoding under both; the default is the
    share-weighted mean, as before."""
    from tests.test_external import _labels, _train

    lab = _labels(tmp_path / "labels13.csv", site=lambda i: [1, 2, 3][i % 3],
                  age=lambda i: 66.65 if i % 3 == 2 else 50 + i)
    folds_dir, fold_dir, _, _ = _train("V10", tiny_data, tmp_path, monkeypatch, label_csv=lab)
    meta = json.load(open(os.path.join(folds_dir, "meta.json")))
    enc = ext.load_fold_encoder(fold_dir, ext.run_spec(meta), "cpu")
    dis = os.path.join(tiny_data, "disconnectomes")
    src = [os.path.join(dis, n) for n in sorted(os.listdir(dis))][:5]
    names = [f"xsoop{j:04d}_NA_NA.nii.gz" for j in range(5)]
    root = ext.stage(str(tmp_path / "x"), dict(zip(names, src)))
    ages = [70.0, 45.5, float("nan"), 89.0, float("nan")]
    shares = {"uclh": 4181 / 6574, "kch": 2393 / 6574}

    def one(site, age):
        st = enc.element.state()
        oh = [1.0 if c == site else 0.0 for c in st["site_categories"]]
        return np.array(oh + [(age - st["age_mean"]) / st["age_sd"]], dtype=np.float32)

    def enc_with(us):
        Z, got = enc.encode_dir(root, dict(zip(names, us)))
        order = {n: i for i, n in enumerate(got)}
        return Z[[order[n] for n in names]]

    za = enc_with([one(1.0, a if np.isfinite(a) else 66.65) for a in ages])
    zb = enc_with([one(2.0, a if np.isfinite(a) else 66.65) for a in ages])
    zm = enc_with([one(3.0, 66.65)] * 5)
    has = np.isfinite(ages)[:, None]
    got = {s: ext.encode_with_rule(enc, root, names, ages, ext.setting_shares(shares, s), tol=1e-5)[0]
           for s in ext.SITE_SETTINGS}
    assert np.abs(got["uclh"] - np.where(has, za, zm)).max() <= 1e-5
    assert np.abs(got["kch"] - np.where(has, zb, zm)).max() <= 1e-5
    assert np.abs(got["shares"] - np.where(has, shares["uclh"] * za + shares["kch"] * zb, zm)).max() <= 1e-5
    assert np.abs(got["uclh"] - got["kch"]).max() > 1e-6            # the setting matters
    assert np.abs(got["uclh"][~has[:, 0]] - got["kch"][~has[:, 0]]).max() <= 1e-6   # not for maps without an age
