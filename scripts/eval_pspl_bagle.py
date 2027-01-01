"""Check the PSPL model and fitter against BAGLE (Lu et al. 2025).

1. Model: magnifications and magnitudes from ``pspl_magnification`` against
   BAGLE's ``PSPL_Phot_noPar_Param1`` / ``PSPL_Phot_Par_Param1`` on random
   parameters, using BAGLE's own parallax vectors; and ``parallax_offsets``
   against ``bagle.parallax.parallax_in_direction``.
2. Fits: events simulated with BAGLE's model on the cadence and noise of
   ``bagle.fake_data.fake_data_multiphot_parallax`` (daily survey photometry in
   240-day bulge seasons plus 30-day follow-up after peak), fit with
   ``fit_pspl``, then scored with BAGLE's own model at the fit and at the truth.

Requires ``pip install bagle`` (its model module only; MultiNest is not used).
Uses astropy's built-in ephemeris to skip BAGLE's 115 MB JPL download.

    python scripts/eval_pspl_bagle.py --n-models 200 --n-events 100
"""

import argparse
import time

import numpy as np
from astropy.coordinates import get_body_barycentric, solar_system_ephemeris
from astropy.time import Time
from bagle import model, parallax

import lightcurve_fitting as lf

solar_system_ephemeris.set("builtin")

ZP = 30.0  # BAGLE's flux zero point


def bagle_model(p, b_sff, mag_src, ra, dec, par=True):
    cls = model.PSPL_Phot_Par_Param1 if par else model.PSPL_Phot_noPar_Param1
    kw = {"raL": ra, "decL": dec} if par else {}
    return cls(p["t0"], p["u0_amp"], p["tE"], p["piE_E"], p["piE_N"],
               np.atleast_1d(b_sff), np.atleast_1d(mag_src), **kw)


def our_mag(t, p, b_sff, mag_src, offsets):
    a = np.array(lf.pspl_magnification(t, p["t0"], p["u0_amp"], p["tE"], p["piE_E"], p["piE_N"],
                                       parallax=None if offsets is None else offsets.tolist()))
    return mag_src - 2.5 * np.log10(a - 1.0 + 1.0 / b_sff), a


def check_models(rng, n):
    worst = {"A_par": 0.0, "mag_par": 0.0, "A_nopar": 0.0, "mag_nopar": 0.0, "offsets": 0.0}
    for _ in range(n):
        ra, dec = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(-0.98, 0.98)))
        p = {"t0": rng.uniform(58000, 61000), "u0_amp": rng.uniform(-1, 1),
             "tE": 10 ** rng.uniform(0, 2.7), "piE_E": rng.uniform(-0.5, 0.5),
             "piE_N": rng.uniform(-0.5, 0.5)}
        b_sff, mag_src = rng.uniform(0.1, 1.0), rng.uniform(16, 21)
        t = p["t0"] + np.linspace(-3, 3, 400) * p["tE"]

        offsets = parallax.parallax_in_direction(ra, dec, t)
        xyz = get_body_barycentric("earth", Time(t + 2400000.5, format="jd", scale="tdb")).xyz.to("AU").value.T
        worst["offsets"] = max(worst["offsets"], np.abs(np.array(lf.parallax_offsets(ra, dec, xyz.tolist())) - offsets).max())

        for par, key in ((True, "par"), (False, "nopar")):
            m = bagle_model(p, b_sff, mag_src, ra, dec, par=par)
            mag, a = our_mag(t, p, b_sff, mag_src, offsets if par else None)
            worst[f"A_{key}"] = max(worst[f"A_{key}"], np.abs(a / m.get_amplification(t) - 1).max())
            worst[f"mag_{key}"] = max(worst[f"mag_{key}"], np.abs(mag - m.get_photometry(t)).max())
    print(f"model agreement over {n} random parameter sets (max |difference|):")
    print(f"  parallax_offsets vs parallax_in_direction: {worst['offsets']:.2e} AU")
    print(f"  no parallax: A rel {worst['A_nopar']:.2e}, mag {worst['mag_nopar']:.2e}")
    print(f"  parallax:    A rel {worst['A_par']:.2e}, mag {worst['mag_par']:.2e}")
    return worst


def multiphot_times(t0):
    """Cadence of bagle.fake_data.fake_data_multiphot_parallax."""
    jan1_2020 = Time("2020-01-01").mjd
    t1, t2 = [], []
    for start in np.arange(jan1_2020, jan1_2020 + 7 * 365.25, 365.25):
        t1.append(np.arange(start + (365.25 - 240) / 2, start + (365.25 - 240) / 2 + 240, 1))
        t2.append(np.arange(start + (365.25 - 180) / 2, start + (365.25 - 180) / 2 + 180, 30))
    t2 = np.concatenate(t2)
    return np.concatenate(t1), t2[t2 > t0]


def add_noise(rng, flux0, mag0, mag):
    """bagle.fake_data.add_photometric_noise with a seeded generator."""
    flux = flux0 * 10 ** ((mag - mag0) / -2.5)
    err = flux ** 0.5
    flux = flux + rng.standard_normal(len(mag)) * err
    return -2.5 * np.log10(flux / flux0) + mag0, 1.087 / err


def bagle_chi2(data, p, b_sff, mag_src, ra, dec):
    m = bagle_model(p, b_sff, mag_src, ra, dec)
    return sum(np.sum(((mag - m.get_photometry(t, filt_idx=k)) / err) ** 2)
               for k, (t, mag, err) in enumerate(data))


def check_fits(rng, n):
    ra, dec = 267.4640833, -34.0622500  # bulge field used in BAGLE's examples
    rows, times = [], []
    for _ in range(n):
        truth = {"t0": rng.uniform(58900, 60700), "u0_amp": rng.uniform(-0.8, 0.8),
                 "tE": 10 ** rng.uniform(1.3, 2.5), "piE_E": rng.uniform(-0.3, 0.3),
                 "piE_N": rng.uniform(-0.3, 0.3)}
        b_sff = rng.uniform(0.3, 1.0, 2)
        mag_src = np.array([rng.uniform(17, 19.5), rng.uniform(16, 18.5)])
        m = bagle_model(truth, b_sff, mag_src, ra, dec)
        t1, t2 = multiphot_times(truth["t0"])
        data = []
        for k, (t, flux0, mag0) in enumerate(((t1, 4000.0, 19.0), (t2, 4000.0, 18.0))):
            mag, err = add_noise(rng, flux0, mag0, m.get_photometry(t, filt_idx=k))
            data.append((t, mag, err))

        bands = []
        for t, mag, err in data:
            flux = 10 ** ((ZP - mag) / 2.5)
            bands.append((t.tolist(), flux.tolist(), (flux * err / 1.0857).tolist(),
                          parallax.parallax_in_direction(ra, dec, t).tolist()))
        start = time.perf_counter()
        fit = lf.fit_pspl(bands)
        times.append(time.perf_counter() - start)

        fb = np.array([b["blend_flux"] for b in fit["bands"]])
        # A band held at F_S = 0 is a constant; BAGLE needs b_sff > 0 to say so.
        fs = np.maximum([b["source_flux"] for b in fit["bands"]], 1e-9 * np.abs(fb))
        fit_b_sff, fit_mag_src = fs / (fs + fb), ZP - 2.5 * np.log10(fs)
        # BAGLE divides by |piE|, so stand in a negligible one when parallax was dropped.
        p_fit = {**fit, "piE_E": fit["piE_E"] or 1e-9}
        chi2_fit = bagle_chi2(data, p_fit, fit_b_sff, fit_mag_src, ra, dec)
        chi2_truth = bagle_chi2(data, truth, b_sff, mag_src, ra, dec)
        rows.append({
            "chi2_fit": chi2_fit, "chi2_truth": chi2_truth, "chi2_ours": fit["chi2"],
            "parallax": fit["parallax"],
            "tE": (fit["tE"] - truth["tE"]) / (fit["tE_err"] or np.nan),
            "piE": np.hypot(fit["piE_E"], fit["piE_N"]) - np.hypot(truth["piE_E"], truth["piE_N"]),
            "same_sign": np.sign(fit["u0_amp"]) == np.sign(truth["u0_amp"]),
            "t0": (fit["t0"] - truth["t0"]) / (fit["t0_err"] or np.nan),
        })

    d = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    dchi2, kept = d["chi2_fit"] - d["chi2_truth"], d["parallax"]
    print(f"\nfits to {n} BAGLE-simulated parallax events (two data sets each), {kept.sum()} with parallax kept:")
    for name, sel in (("kept", kept), ("dropped", ~kept)):
        if sel.any():
            print(f"  parallax {name}: BAGLE χ² at our fit − at truth: median {np.median(dchi2[sel]):+.1f}, "
                  f"≤ +1 for {np.mean(dchi2[sel] <= 1):.0%}, max {dchi2[sel].max():+.1f}")
    print(f"  our χ² vs BAGLE χ² at the same parameters: max |Δ| "
          f"{np.abs(d['chi2_ours'] - d['chi2_fit']).max():.2e} (flux vs mag errors)")
    good = kept & (dchi2 <= 9)
    print(f"  kept, Δχ² ≤ 9: tE pull median {np.nanmedian(d['tE'][good]):+.2f}, "
          f"68% |pull| {np.nanpercentile(np.abs(d['tE'][good]), 68):.2f}; "
          f"|piE| − truth median {np.median(d['piE'][good]):+.3f}, "
          f"68% {np.percentile(np.abs(d['piE'][good]), 68):.3f}; "
          f"u0 sign matches truth {np.mean(d['same_sign'][good]):.0%}")
    print(f"  fit time per event: median {1e3 * np.median(times):.1f} ms, "
          f"max {1e3 * np.max(times):.1f} ms ({len(data[0][0]) + len(data[1][0])} points)")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-models", type=int, default=200)
    ap.add_argument("--n-events", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    check_models(rng, args.n_models)
    check_fits(rng, args.n_events)


if __name__ == "__main__":
    main()
