# Microlensing (PSPL)

## Overview

`fit_pspl` fits a point-source point-lens (PSPL) microlensing model, with or
without annual parallax, to multi-band photometry. Parameters follow
[BAGLE](https://github.com/MovingUniverseLab/BAGLE_Microlensing)'s
`PSPL_Phot_Par_Param1` ([Lu et al. 2025](https://arxiv.org/abs/2512.03364)),
including its Solar System barycentric frame for `t0` and the parallax vector.
A fit is therefore a valid starting point for BAGLE, or for any sampler that
uses the same model. It is built for alert brokers, where every light curve in
the Galactic plane needs a fit in milliseconds.

## Model

$$
\vec u(t) = |u_0|\,\hat u_0 + \tau\,\hat\pi_E - |\pi_E|\,\vec P(t),
\qquad \tau = \frac{t - t_0}{t_E}
$$

$$
A(u) = \frac{u^2 + 2}{u\sqrt{u^2 + 4}},
\qquad F_b(t) = F_{S,b}\,A(t) + F_{B,b}
$$

$\vec P(t)$ is the observer's barycentric position, negated and projected onto
East and North at the target, in AU: exactly what BAGLE's
`parallax.parallax_in_direction` returns. `parallax_offsets` computes it from
observer positions, so the caller chooses the ephemeris and the observatory
(Earth, or a spacecraft such as Roman). $\hat u_0$ is perpendicular to
$\hat\pi_E$, on the side BAGLE's sign of `u0_amp` selects. Without parallax
$|u|^2 = u_0^2 + \tau^2$, which is the same in every frame.

Fluxes may be total or difference fluxes. With difference fluxes the
reference-image flux is absorbed into $F_B$, so $F_S$ is still the source flux
but BAGLE's `b_sff` $= F_S / (F_S + F_B)$ needs the reference flux added back.

## Fitting

Source and blend fluxes enter linearly, so they are solved by weighted least
squares at each trial, with $F_S \ge 0$ (variable projection). That leaves
three nonlinear parameters ($t_0, u_0, t_E$) without parallax, and five with.

1. Grid over $t_0$ (the data span, extended by 20%, plus the five most
   significant points), $t_E$ (12 log steps from the cadence to 3× the span) and
   $u_0$ (6 values), on a thinned light curve: every k-th point plus the 100
   most significant, so a short spike in dense data survives.
2. Refine the best grid point for each of four distinct $t_0$ with Nelder-Mead
   on the thinned light curve; polish the best on all points.
3. If the no-parallax fit beats a flat light curve by
   `parallax_min_delta_chi2` and every band has parallax offsets, start the
   five-parameter fit from 16 seeds: $|\pi_E| \in \{0.05, 0.5\}$, four
   directions, both signs of $u_0$. Each seed is the no-parallax solution moved
   into the barycentric frame for that $\vec\pi_E$, so $u(t)$ matches near the
   peak. The best two are polished on all points, and the result is kept only
   if it lowers χ².
4. Errors come from the Fisher matrix over all parameters, scaled by the
   reduced χ² when it exceeds 1.

The result also reports `chi2_flat` (a constant flux per band),
`chi2_no_parallax`, `peak_magnification` $= A(|u_0|)$, and `max_outlier_run`:
the longest time-ordered run of same-sign residuals beyond 3σ, which flags
anomalies such as planets or binary lenses.

Near the ecliptic, which includes the Galactic bulge, the $u_0 \to -u_0$,
$\pi_{E,\perp} \to -\pi_{E,\perp}$ twin fits about as well as the true solution.
The fitter returns whichever has the lower χ². Use a sampler when both modes
matter.

## Validation against BAGLE

`scripts/eval_pspl_bagle.py` compares the model and the fits with BAGLE 1.0.5:

| Check | Result |
|---|---|
| `parallax_offsets` vs `parallax_in_direction` (200 random targets) | max 3e-16 AU |
| Magnification, no parallax / parallax (200 random parameter sets) | max relative difference 8e-16 / 1e-14 |
| Magnitudes vs `get_photometry` | max 1e-14 mag |
| BAGLE χ² at our fit − at the truth (100 simulated parallax events) | ≤ +1 for 99%, ≤ +9 for all, median −7.3 |
| $t_E$ pull | 68% within 0.98σ |
| $\lvert\pi_E\rvert$ − truth | 68% within 0.05 |
| Fit time, about 1,700 points in two data sets, with parallax | median 33 ms, max 63 ms |

Events are simulated with BAGLE's `PSPL_Phot_Par_Param1` on the cadence and
noise of `bagle.fake_data.fake_data_multiphot_parallax`: daily photometry
in 240-day bulge seasons over seven years, plus 30-day follow-up after the
peak. Timings are on an M1 Max with 10 cores. The fit spreads its seeds across
cores.

## Usage

```python
import lightcurve_fitting as lcf
from bagle import parallax

# One tuple per data set: (MJD, flux, flux_err, P(t) or None).
bands = [
    (t, flux, flux_err, parallax.parallax_in_direction(ra, dec, t).tolist()),
]
fit = lcf.fit_pspl(bands)
fit["t0"], fit["u0_amp"], fit["tE"], fit["piE_E"], fit["piE_N"]
```

```rust
use lightcurve_fitting::{fit_pspl, parallax_offsets, PsplBand, PsplFitOptions};

let band = PsplBand {
    times: mjd,
    flux,
    flux_err,
    parallax: Some(parallax_offsets(ra, dec, &observer_xyz_au)),
};
let fit = fit_pspl(&[band], &PsplFitOptions::default());
```
