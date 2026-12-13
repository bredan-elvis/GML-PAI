#!/usr/bin/env python3
"""
GML-PAI v7.0 Reproducibility & Benchmark Verification Suite
===========================================================
Self-contained verification script for `gml_pai_v70_production_data.json`.

Checks performed:
  1. Item Bank (112 items): IDs, tier counts, 50/50 polarity balance per dimension,
     monotonic IRT thresholds on all 104 calibrated items, ELI5 coverage, and
     readability stats (Flesch-Kincaid grade & Flesch Reading Ease).
  2. Political Party Library (805 parties): 645 6-axis (117 countries) / 160 5-axis
     (144 countries total), zero NaNs/Infs, strictly positive SEs, C6 bridge audit.
  3. Regional SPD Covariance Matrices (9 matrices: Global + 8 regions): exact
     6x6 shape, symmetry, strictly positive eigenvalues, N=285,816 total obs.
  4. Regional Percentile CDF Tables (9 regions x 6 axes x 21 knots): exact shape
     and monotonic non-decreasing quantile knots.
  5. Exact 7D Laplace MAP + Uncertainty-Weighted & Salience-Weighted Mahalanobis
     Distance sanity test on synthetic political archetypes (Green Pluralist,
     Traditional Nationalist, Market Liberal, Social Democrat).

Usage:
  python3 artifacts/file_generation/ttl=63d/output/reproduce_v70_benchmarks.py
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import sys
from typing import Dict, List, Tuple

import numpy as np

try:
    import pyphen
    _PYPHEN_DIC = pyphen.Pyphen(lang="en_US")
except ImportError:
    _PYPHEN_DIC = None


CORE_DIMS = ["C1", "C2", "C3", "C4", "C5", "C6"]
DIM_IDX = {d: i for i, d in enumerate(CORE_DIMS)}

SYNTHETIC_ARCHETYPES = {
    "Green Pluralist": np.array([1.0, 1.3, 1.2, -0.3, -0.7, 1.6], dtype=float),
    "Traditional Nationalist": np.array([-0.9, -1.2, -0.9, 0.4, 0.9, -1.2], dtype=float),
    "Market Liberal": np.array([-1.3, 0.6, 1.2, -0.7, -0.7, -0.5], dtype=float),
    "Social Democrat": np.array([1.2, 0.9, 0.9, -0.6, -0.5, 0.9], dtype=float),
}


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not w:
        return 0
    if _PYPHEN_DIC is not None:
        return max(1, len(_PYPHEN_DIC.inserted(w).split("-")))
    # Heuristic fallback if pyphen is unavailable
    groups = re.findall(r"[aeiouy]+", w)
    cnt = len(groups)
    if w.endswith("e") and cnt > 1:
        cnt -= 1
    return max(1, cnt)


def readability_metrics(text: str) -> Tuple[int, float, float]:
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", text)
    if not words:
        return 0, 0.0, 100.0
    n_sents = max(1, len(sents))
    n_words = len(words)
    n_syls = sum(count_syllables(w) for w in words)
    fk = 0.39 * (n_words / n_sents) + 11.8 * (n_syls / n_words) - 15.59
    fre = 206.835 - 1.015 * (n_words / n_sents) - 84.6 * (n_syls / n_words)
    return n_words, fk, fre


def expit(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def grm_probs_derivs(eta_lin: float, a: float, b: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 5-category Graded Response Model probabilities and 1st/2nd log-derivatives w.r.t. eta_lin."""
    pstar = [1.0] + [expit(eta_lin - a * bk) for bk in b] + [0.0]
    dpstar = [0.0] + [p * (1.0 - p) for p in pstar[1:5]] + [0.0]
    d2pstar = [0.0] + [p * (1.0 - p) * (1.0 - 2.0 * p) for p in pstar[1:5]] + [0.0]

    probs = np.zeros(5, dtype=float)
    dlogp = np.zeros(5, dtype=float)
    d2logp = np.zeros(5, dtype=float)
    for k in range(5):
        pk = max(pstar[k] - pstar[k + 1], 1e-12)
        dpk = dpstar[k] - dpstar[k + 1]
        d2pk = d2pstar[k] - d2pstar[k + 1]
        probs[k] = pk
        dlogp[k] = dpk / pk
        d2logp[k] = (d2pk * pk - dpk * dpk) / (pk * pk)
    return probs, dlogp, d2logp


def fit_7d_map(obs: List[dict], sigma_r: np.ndarray, sigma_eta: float = 0.65) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """7D Laplace-approximated MAP matching production JS `fit7DMap`."""
    p0 = np.zeros((7, 7), dtype=float)
    p0[:6, :6] = np.linalg.inv(sigma_r)
    p0[6, 6] = 1.0 / (sigma_eta * sigma_eta)

    x = np.zeros(7, dtype=float)
    if not obs:
        cov0 = np.linalg.inv(p0)
        return x, np.sqrt(np.maximum(np.diag(cov0), 1e-9)), cov0

    def eval_obj_grad_hess(xv: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        p0x = p0 @ xv
        obj = 0.5 * float(xv @ p0x)
        grad = p0x.copy()
        H = p0.copy()
        for ob in obs:
            d_idx = ob["dIdx"]
            a = ob["a"]
            sj = ob["sJ"]
            eta_lin = a * xv[d_idx] + sj * xv[6]
            probs, dlogp, d2logp = grm_probs_derivs(eta_lin, a, ob["b"])
            y = ob["yRec"]
            obj -= math.log(probs[y])
            dl = dlogp[y]
            w = max(-d2logp[y], 1e-6)
            grad[d_idx] -= a * dl
            if sj != 0:
                grad[6] -= sj * dl
            H[d_idx, d_idx] += w * a * a
            if sj != 0:
                H[d_idx, 6] += w * a * sj
                H[6, d_idx] += w * a * sj
                H[6, 6] += w * sj * sj
        return obj, grad, H

    for _ in range(35):
        obj, grad, H = eval_obj_grad_hess(x)
        H_reg = H + np.eye(7) * 1e-6
        step = np.linalg.solve(H_reg, grad)
        alpha = 1.0
        improved = False
        for _ls in range(12):
            cand = np.clip(x - alpha * step, -3.5, 3.5)
            cand_obj, _, _ = eval_obj_grad_hess(cand)
            if cand_obj <= obj + 1e-9:
                x = cand
                improved = True
                break
            alpha *= 0.5
        if not improved or float(np.linalg.norm(alpha * step)) < 1e-6:
            break

    _, _, H_final = eval_obj_grad_hess(x)
    cov = np.linalg.inv(H_final + np.eye(7) * 1e-6)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-9))
    return x, se, cov


def weighted_mahalanobis_match(
    theta6: np.ndarray,
    cov_post6: np.ndarray,
    party: dict,
    salience_dims: List[str] | None = None,
    tau: float = 1.25,
    z90: float = 1.64485,
) -> Tuple[float, float, float, float]:
    """Exact production party-matching formula (fixed-scale d_W^2 + full-covariance delta-method 90% CI)."""
    sal_set = set(salience_dims or [])
    base_w = [1.5 if d in sal_set else 1.0 for d in CORE_DIMS]
    active_idx = [0, 1, 2, 3, 4] if party.get("c6p", False) else [0, 1, 2, 3, 4, 5]
    w_sum = sum(base_w[i] for i in active_idx)
    w_act = np.array([base_w[i] / w_sum for i in active_idx], dtype=float)

    p_vec = np.array([party["v"][i] for i in active_idx], dtype=float)
    p_se = np.array([party["se"][i] for i in active_idx], dtype=float)
    delta = theta6[active_idx] - p_vec

    d2 = float(np.sum(w_act * delta * delta))
    sig_tot = cov_post6[np.ix_(active_idx, active_idx)] + np.diag(p_se ** 2)
    W = np.diag(w_act)
    w_delta = W @ delta
    ws = W @ sig_tot
    var_d2 = 4.0 * float(w_delta @ sig_tot @ w_delta) + 2.0 * float(np.trace(ws @ ws))
    se_d2 = math.sqrt(max(var_d2, 1e-12))

    match_pct = 100.0 * math.exp(-d2 / (2.0 * tau * tau))
    lo90 = 100.0 * math.exp(-max(0.0, d2 + z90 * se_d2) / (2.0 * tau * tau))
    hi90 = 100.0 * math.exp(-max(0.0, d2 - z90 * se_d2) / (2.0 * tau * tau))
    return d2, match_pct, lo90, hi90


def verify_items(data: dict) -> None:
    items = data["items"]
    eli5 = data.get("eli5", {})
    assert len(items) == 112, f"Expected 112 items, found {len(items)}"

    ids = [it["id"] for it in items]
    assert len(set(ids)) == 112, "Duplicate item IDs detected"
    assert set(ids) == set(eli5.keys()), "ELI5 map does not match 112 item IDs"

    pol_counts: Dict[str, Dict[int, int]] = {}
    irt_count = 0
    non_irt_count = 0
    fks, fres, wcs = [], [], []

    for it in items:
        dim = it["dim"]
        pol = it["pol"]
        assert pol in (-1, 1), f"Invalid polarity {pol} on {it['id']}"
        pol_counts.setdefault(dim, {1: 0, -1: 0})[pol] += 1

        a = it.get("a")
        b = it.get("b")
        if a is not None and b is not None:
            irt_count += 1
            assert 0.5 <= a <= 3.0, f"Out-of-range a={a} on {it['id']}"
            assert len(b) == 4, f"Expected 4 thresholds on {it['id']}"
            assert all(b[i] < b[i + 1] for i in range(3)), f"Non-monotonic thresholds {b} on {it['id']}"
        else:
            non_irt_count += 1

        parts = [it["prompt"]]
        if it.get("sa"):
            parts.append(it["sa"])
        if it.get("sb"):
            parts.append(it["sb"])
        wc, fk, fre = readability_metrics(" ".join(parts))
        wcs.append(wc)
        fks.append(fk)
        fres.append(fre)

    assert irt_count == 104 and non_irt_count == 8, f"Expected 104 IRT + 8 non-IRT, got {irt_count}/{non_irt_count}"
    for dim, counts in pol_counts.items():
        assert counts[1] == counts[-1], f"Dimension {dim} polarity imbalanced: {counts}"

    mean_fk = float(np.mean(fks))
    max_fk = float(np.max(fks))
    mean_fre = float(np.mean(fres))
    assert max_fk < 8.0, f"Max FK grade {max_fk:.2f} exceeds 8.0 ceiling"
    print(
        f"[PASS] 1. Item Bank (112 items: 104 IRT + 8 descriptive, 100% 50/50 polarity, "
        f"0 non-monotonic thresholds, mean FK={mean_fk:.2f}, max FK={max_fk:.2f}, mean FRE={mean_fre:.2f})"
    )


def verify_parties(data: dict) -> None:
    parties = data["parties"]
    assert len(parties) == 805, f"Expected 805 parties, found {len(parties)}"

    c6_active = 0
    c6_proxy = 0
    gps_bridged = 0
    all_countries = set()
    c6_countries = set()

    for p in parties:
        all_countries.add(p["c"])
        v = p["v"]
        se = p["se"]
        assert len(v) == 6 and len(se) == 6, f"Bad vector length on {p['id']}"
        is_c6p = bool(p.get("c6p", False))
        for idx in range(6):
            if idx == 5 and is_c6p:
                assert v[idx] is None, f"Expected v[5] is None on c6p party {p['id']}, got {v[idx]}"
            else:
                assert v[idx] is not None and math.isfinite(v[idx]), f"Non-finite v[{idx}] on {p['id']}"
            assert math.isfinite(se[idx]) and se[idx] > 0.0, f"Invalid se[{idx}]={se[idx]} on {p['id']}"
        if p.get("c6p", False):
            c6_proxy += 1
        else:
            c6_active += 1
            c6_countries.add(p["c"])
            if p.get("c6src") == "GPS-2019-bridge":
                gps_bridged += 1

    assert len(all_countries) == 144, f"Expected 144 total countries, got {len(all_countries)}"
    assert c6_active == 645 and c6_proxy == 160, f"Expected 645/160 split, got {c6_active}/{c6_proxy}"
    assert len(c6_countries) == 117, f"Expected 117 6-axis countries, got {len(c6_countries)}"
    assert gps_bridged == 239, f"Expected 239 GPS-2019 bridged parties, got {gps_bridged}"
    print(
        f"[PASS] 2. Party Library (805 parties / 144 countries: 645 6-axis across 117 countries "
        f"[406 CHES + 239 GPS-2019 bridged], 160 5-axis masked (v[5]=null), 0 NaNs, all SE > 0)"
    )


def verify_priors_spd(data: dict) -> None:
    priors = data["priors"]
    mats = {"Global": priors["global"]}
    total_obs = 0
    for rname, robj in priors["regions"].items():
        mats[rname] = robj["mat"]
        total_obs += int(robj["n_obs"])

    assert len(mats) == 9, f"Expected 9 covariance matrices, got {len(mats)}"
    assert total_obs == 285816, f"Expected 285,816 total survey obs, got {total_obs}"

    min_eig_all = float("inf")
    for name, mat in mats.items():
        arr = np.array(mat, dtype=float)
        assert arr.shape == (6, 6), f"Prior {name} wrong shape {arr.shape}"
        sym_err = float(np.max(np.abs(arr - arr.T)))
        assert sym_err < 1e-10, f"Prior {name} not symmetric (err={sym_err})"
        evals = np.linalg.eigvalsh(arr)
        assert evals[0] > 0.0, f"Prior {name} not SPD (min_eig={evals[0]})"
        min_eig_all = min(min_eig_all, float(evals[0]))

    print(
        f"[PASS] 3. Regional SPD Covariance Priors (9 matrices, N={total_obs:,} respondents, "
        f"all symmetric & strictly positive-definite, global min eigenvalue={min_eig_all:.4f})"
    )


def verify_percentiles(data: dict) -> None:
    pct = data["percentiles"]
    knots = pct["p"]
    assert len(knots) == 21 and knots[0] == 0 and knots[-1] == 100, "Unexpected quantile knot grid"
    q_map = pct["q"]
    assert len(q_map) == 9, f"Expected 9 regional percentile tables, got {len(q_map)}"

    for rname, axes_q in q_map.items():
        assert len(axes_q) == 6, f"Region {rname} does not have 6 axes"
        for ax_idx, vals in enumerate(axes_q):
            assert len(vals) == 21, f"Region {rname} axis {ax_idx} does not have 21 knots"
            assert all(vals[i] <= vals[i + 1] for i in range(20)), f"Non-monotonic quantiles in {rname} C{ax_idx+1}"

    print(
        f"[PASS] 4. Regional Empirical Percentile CDFs (9 regions x 6 axes x 21 knots, "
        f"N={pct['n']:,} across {pct['c']} countries, 100% monotonic)"
    )


def verify_map_and_matching(data: dict) -> None:
    # Select 8 calibrated items per dimension (48 balanced items across C1-C6)
    core_items = []
    for d in CORE_DIMS:
        dim_its = [it for it in data["items"] if it["dim"] == d and it.get("a") is not None]
        core_items.extend(dim_its[:8])
    assert len(core_items) == 48, f"Expected 48 balanced core items, got {len(core_items)}"

    sigma_global = np.array(data["priors"]["global"], dtype=float)
    us_parties = [p for p in data["parties"] if p["c"] == "US"]
    assert len(us_parties) >= 2, "Expected US parties for sanity test"
    dem = next(p for p in us_parties if p["p"] == "Dem")
    rep = next(p for p in us_parties if p["p"] == "Rep")

    rng = np.random.default_rng(70)
    n_reps = 10
    all_rmses = []
    all_ses = []
    for name, true_theta in SYNTHETIC_ARCHETYPES.items():
        rep_thetas = []
        for _ in range(n_reps):
            obs = []
            true_eta = 0.20  # mild acquiescence bias
            for it in core_items:
                d_idx = DIM_IDX[it["dim"]]
                a = float(it["a"])
                b = [float(x) for x in it["b"]]
                sj = 0.0 if it["type"] == "bipolar_forced_choice_5pt" else float(it["pol"])
                eta_lin = a * true_theta[d_idx] + sj * true_eta
                probs, _, _ = grm_probs_derivs(eta_lin, a, b)
                y_rec = int(rng.choice(5, p=probs))
                obs.append({"dIdx": d_idx, "a": a, "b": b, "sJ": sj, "yRec": y_rec})

            x_hat, se_hat, cov_hat = fit_7d_map(obs, sigma_global)
            theta_hat = x_hat[:6]
            cov6 = cov_hat[:6, :6]
            rep_thetas.append(theta_hat)
            all_rmses.append(float(np.sqrt(np.mean((theta_hat - true_theta) ** 2))))
            all_ses.append(float(np.mean(se_hat[:6])))
            assert np.all(se_hat[:6] > 0.0) and np.all(se_hat[:6] < 0.70), f"Unexpected SEs for {name}: {se_hat[:6]}"

        mean_theta = np.mean(rep_thetas, axis=0)
        bias_rmse = float(np.sqrt(np.mean((mean_theta - true_theta) ** 2)))
        assert bias_rmse < 0.35, f"Excessive mean recovery error for {name}: {bias_rmse:.4f}"

        # Verify weighted Mahalanobis matching (equal weights vs salience-weighted) on mean recovered profile
        for p in us_parties:
            d2_eq, m_eq, lo_eq, hi_eq = weighted_mahalanobis_match(mean_theta, cov6, p)
            d2_sal, m_sal, lo_sal, hi_sal = weighted_mahalanobis_match(mean_theta, cov6, p, salience_dims=["C1", "C6"])
            assert 0.0 <= lo_eq <= m_eq <= hi_eq <= 100.0, f"Invalid CI ordering on {p['p']}"
            assert 0.0 <= lo_sal <= m_sal <= hi_sal <= 100.0, f"Invalid salience CI ordering on {p['p']}"
            assert d2_eq >= 0.0 and d2_sal >= 0.0

        # Directional face-validity check: Green Pluralist / Social Democrat closer to Dem; Traditional Nationalist closer to Rep
        _, m_dem, _, _ = weighted_mahalanobis_match(mean_theta, cov6, dem)
        _, m_rep, _, _ = weighted_mahalanobis_match(mean_theta, cov6, rep)
        if name in ("Green Pluralist", "Social Democrat"):
            assert m_dem > m_rep, f"Expected {name} closer to Dem ({m_dem:.1f}%) than Rep ({m_rep:.1f}%)"
        elif name == "Traditional Nationalist":
            assert m_rep > m_dem, f"Expected {name} closer to Rep ({m_rep:.1f}%) than Dem ({m_dem:.1f}%)"

    mean_rmse = float(np.mean(all_rmses))
    mean_se = float(np.mean(all_ses))
    assert mean_rmse < 0.48, f"Overall 48-item Monte Carlo RMSE too high: {mean_rmse:.4f}"
    print(
        f"[PASS] 5. 7D Laplace MAP & Weighted Mahalanobis Sanity Test "
        f"(4 synthetic archetypes x {n_reps} reps @ 48 items: mean RMSE={mean_rmse:.4f}, "
        f"mean SE={mean_se:.4f}, salience CIs & directional validity verified)"
    )


def main() -> int:
    default_path = pathlib.Path(__file__).resolve().parent / "gml_pai_v70_production_data.json"
    data_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else default_path
    if not data_path.exists():
        print(f"[FAIL] Production data file not found: {data_path}", file=sys.stderr)
        return 1

    print(f"GML-PAI v7.0 Benchmark Verification — {data_path.name}")
    print("=" * 78)
    data = json.loads(data_path.read_text(encoding="utf-8"))

    verify_items(data)
    verify_parties(data)
    verify_priors_spd(data)
    verify_percentiles(data)
    verify_map_and_matching(data)

    print("=" * 78)
    print("ALL 5 BENCHMARK SUITES PASSED (100% VERIFIED).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
