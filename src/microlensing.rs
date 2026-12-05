//! Point-source point-lens (PSPL) microlensing fits in the BAGLE convention.
//!
//! Parameters follow BAGLE's `PSPL_Phot_Par_Param1` (Lu et al. 2025): t0 and
//! the parallax vector are in the Solar System barycentric frame, so a fit
//! here can seed BAGLE or any sampler built on the same model.
//!
//!   u(t) = |u0|·û0 + τ·π̂E − |πE|·P(t),     τ = (t − t0) / tE
//!   A(u) = (u² + 2) / (u·√(u² + 4))
//!   F_b(t) = F_S,b·A(t) + F_B,b
//!
//! P(t) is the observer's barycentric position, negated and projected onto
//! East/North at the target, in AU (BAGLE's `parallax_in_direction`). û0 is
//! perpendicular to π̂E, on the side BAGLE's sign of u0_amp picks. Without
//! parallax |u|² = u0² + τ², which is the same in every frame.
//!
//! Source and blend fluxes enter linearly, so they are solved by weighted
//! least squares at every trial (variable projection), with F_S ≥ 0. That
//! leaves three nonlinear parameters (t0, u0, tE) without parallax and five
//! with, searched by a grid seed and Nelder-Mead. Fluxes may be total or
//! difference fluxes: a reference-image offset is absorbed into F_B.

use argmin::core::{CostFunction, Error as ArgminError, Executor};
use argmin::solver::neldermead::NelderMead;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::flare::spd_inverse;

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Point-lens magnification at separation `u` (Einstein radii).
#[inline]
pub fn pspl_amplification(u: f64) -> f64 {
    let u = u.max(1e-10);
    let u2 = u * u;
    (u2 + 2.0) / (u * (u2 + 4.0).sqrt())
}

/// BAGLE's `u0_hat_from_thetaE_hat`: the unit vector to closest approach,
/// perpendicular to the motion, with u0_amp > 0 meaning u0_E > 0 (Gould 2004).
fn u0_hat(dir: [f64; 2], u0_amp: f64) -> [f64; 2] {
    let same_sign = dir[0] * dir[1] > 0.0;
    let (e, n) = (dir[0].abs(), dir[1].abs());
    if u0_amp > 0.0 {
        [n, if same_sign { -e } else { e }]
    } else {
        [-n, if same_sign { e } else { -e }]
    }
}

/// Model parameters, named as in BAGLE `PSPL_Phot_Par_Param1`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PsplParams {
    /// MJD of closest approach in the barycentric frame.
    pub t0: f64,
    /// Impact parameter in Einstein radii; its sign only matters with parallax.
    pub u0_amp: f64,
    /// Einstein crossing time in days.
    #[serde(rename = "tE")]
    pub te: f64,
    #[serde(rename = "piE_E")]
    pub pie_e: f64,
    #[serde(rename = "piE_N")]
    pub pie_n: f64,
}

/// Lens-source separation geometry for one parameter set.
struct Geometry {
    t0: f64,
    te: f64,
    u0: [f64; 2],
    dir: [f64; 2],
    pie: f64,
}

impl Geometry {
    fn new(p: &PsplParams) -> Self {
        let pie = p.pie_e.hypot(p.pie_n);
        let dir = if pie > 0.0 {
            [p.pie_e / pie, p.pie_n / pie]
        } else {
            [1.0, 0.0]
        };
        let hat = u0_hat(dir, p.u0_amp);
        let a = p.u0_amp.abs();
        Geometry {
            t0: p.t0,
            te: p.te,
            u0: [a * hat[0], a * hat[1]],
            dir,
            pie,
        }
    }

    #[inline]
    fn u(&self, t: f64, offset: [f64; 2]) -> f64 {
        let tau = (t - self.t0) / self.te;
        let e = self.u0[0] + tau * self.dir[0] - self.pie * offset[0];
        let n = self.u0[1] + tau * self.dir[1] - self.pie * offset[1];
        e.hypot(n)
    }
}

/// Magnification at each time. `parallax` is P(t) per time; None means no parallax.
pub fn pspl_magnification(
    times: &[f64],
    params: &PsplParams,
    parallax: Option<&[[f64; 2]]>,
) -> Vec<f64> {
    match parallax {
        Some(off) => {
            assert_eq!(
                off.len(),
                times.len(),
                "parallax must have one row per time"
            );
            let g = Geometry::new(params);
            times
                .iter()
                .zip(off)
                .map(|(&t, &o)| pspl_amplification(g.u(t, o)))
                .collect()
        }
        None => {
            let u0 = params.u0_amp;
            times
                .iter()
                .map(|&t| {
                    let tau = (t - params.t0) / params.te;
                    pspl_amplification(u0.hypot(tau))
                })
                .collect()
        }
    }
}

/// P(t) for a target at (ra, dec) in degrees, from the observer's barycentric
/// ICRS position in AU at each time (BAGLE `parallax_in_direction`).
pub fn parallax_offsets(ra_deg: f64, dec_deg: f64, observer_xyz_au: &[[f64; 3]]) -> Vec<[f64; 2]> {
    let (ra, dec) = (ra_deg.to_radians(), dec_deg.to_radians());
    let east = [-ra.sin(), ra.cos(), 0.0];
    let north = [-dec.sin() * ra.cos(), -dec.sin() * ra.sin(), dec.cos()];
    observer_xyz_au
        .iter()
        .map(|x| {
            let dot = |v: &[f64; 3]| -(x[0] * v[0] + x[1] * v[1] + x[2] * v[2]);
            [dot(&east), dot(&north)]
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Inputs, options, results
// ---------------------------------------------------------------------------

/// One photometric data set: a band, or a band seen from one observatory.
#[derive(Debug, Clone, Default)]
pub struct PsplBand {
    /// MJD.
    pub times: Vec<f64>,
    pub flux: Vec<f64>,
    pub flux_err: Vec<f64>,
    /// P(t) per point, (East, North) in AU. Required on every band to fit parallax.
    pub parallax: Option<Vec<[f64; 2]>>,
}

#[derive(Debug, Clone)]
pub struct PsplFitOptions {
    /// Fit πE when every band carries parallax offsets.
    pub fit_parallax: bool,
    /// Δχ² over a flat light curve the no-parallax fit must reach before πE is fit.
    pub parallax_min_delta_chi2: f64,
    pub te_min: f64,
    pub te_max: f64,
    pub u0_max: f64,
    pub pie_max: f64,
    /// Bands with fewer usable points are left out.
    pub min_band_points: usize,
}

impl Default for PsplFitOptions {
    fn default() -> Self {
        PsplFitOptions {
            fit_parallax: true,
            parallax_min_delta_chi2: 25.0,
            te_min: 0.05,
            te_max: 3000.0,
            u0_max: 3.0,
            pie_max: 10.0,
            min_band_points: 3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsplBandFit {
    pub source_flux: f64,
    pub source_flux_err: Option<f64>,
    /// Blend flux, plus any reference offset when fitting difference fluxes.
    pub blend_flux: f64,
    pub blend_flux_err: Option<f64>,
    pub n_points: usize,
}

impl PsplBandFit {
    /// BAGLE's b_sff = F_S / (F_S + F_B); meaningful only for total fluxes.
    pub fn b_sff(&self) -> f64 {
        self.source_flux / (self.source_flux + self.blend_flux)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsplFitResult {
    #[serde(flatten)]
    pub params: PsplParams,
    pub t0_err: Option<f64>,
    pub u0_amp_err: Option<f64>,
    #[serde(rename = "tE_err")]
    pub te_err: Option<f64>,
    #[serde(rename = "piE_E_err")]
    pub pie_e_err: Option<f64>,
    #[serde(rename = "piE_N_err")]
    pub pie_n_err: Option<f64>,
    /// Whether πE was fit; if not, piE_E = piE_N = 0 and u0_amp ≥ 0.
    pub parallax: bool,
    /// One entry per input band, None where the band had too few points.
    pub bands: Vec<Option<PsplBandFit>>,
    /// A(|u0|), the magnification at closest approach in the fit's frame.
    pub peak_magnification: f64,
    pub chi2: f64,
    pub chi2_no_parallax: f64,
    /// χ² of a constant flux per band.
    pub chi2_flat: f64,
    pub n_points: usize,
    pub n_params: usize,
    /// Longest time-ordered run of same-sign residuals beyond 3σ.
    pub max_outlier_run: usize,
}

impl PsplFitResult {
    pub fn delta_chi2(&self) -> f64 {
        self.chi2_flat - self.chi2
    }

    pub fn reduced_chi2(&self) -> f64 {
        self.chi2 / (self.n_points.saturating_sub(self.n_params).max(1)) as f64
    }
}

// ---------------------------------------------------------------------------
// Problem
// ---------------------------------------------------------------------------

/// Points from every kept band, with y centred on each band's weighted mean.
struct Problem {
    t: Vec<f64>,
    y: Vec<f64>,
    w: Vec<f64>,
    band: Vec<usize>,
    off: Vec<[f64; 2]>,
    nb: usize,
    t0_lo: f64,
    t0_hi: f64,
    ln_te_lo: f64,
    ln_te_hi: f64,
    u0_max: f64,
    pie_max: f64,
}

struct Profile {
    chi2: f64,
    fs: Vec<f64>,
    fb: Vec<f64>,
}

// θ = [t0, u0_amp, ln tE] or [t0, u0_amp, ln tE, piE_E, piE_N].
fn params_of(theta: &[f64]) -> PsplParams {
    let (pie_e, pie_n) = if theta.len() == 5 {
        (theta[3], theta[4])
    } else {
        (0.0, 0.0)
    };
    PsplParams {
        t0: theta[0],
        u0_amp: theta[1],
        te: theta[2].exp(),
        pie_e,
        pie_n,
    }
}

impl Problem {
    fn n(&self) -> usize {
        self.t.len()
    }

    fn subset(&self, idx: &[usize]) -> Problem {
        let pick = |v: &[f64]| idx.iter().map(|&i| v[i]).collect::<Vec<_>>();
        Problem {
            t: pick(&self.t),
            y: pick(&self.y),
            w: pick(&self.w),
            band: idx.iter().map(|&i| self.band[i]).collect(),
            off: idx.iter().map(|&i| self.off[i]).collect(),
            ..*self
        }
    }

    fn amplifications(&self, theta: &[f64], out: &mut Vec<f64>) {
        out.clear();
        let p = params_of(theta);
        if theta.len() == 5 {
            let g = Geometry::new(&p);
            out.extend(
                self.t
                    .iter()
                    .zip(&self.off)
                    .map(|(&t, &o)| pspl_amplification(g.u(t, o))),
            );
        } else {
            out.extend(
                self.t
                    .iter()
                    .map(|&t| pspl_amplification(p.u0_amp.hypot((t - p.t0) / p.te))),
            );
        }
    }

    /// Best non-negative source flux and free blend flux per band for these magnifications.
    fn solve(&self, amp: &[f64]) -> Profile {
        // Per band: Σw, ΣwA, ΣwA², Σwy, ΣwAy, Σwy².
        let mut s = vec![[0.0f64; 6]; self.nb];
        for i in 0..self.n() {
            let (w, a, y) = (self.w[i], amp[i], self.y[i]);
            let b = &mut s[self.band[i]];
            b[0] += w;
            b[1] += w * a;
            b[2] += w * a * a;
            b[3] += w * y;
            b[4] += w * a * y;
            b[5] += w * y * y;
        }
        let mut fs = vec![0.0; self.nb];
        let mut fb = vec![0.0; self.nb];
        let mut chi2 = 0.0;
        for (b, [sw, sa, saa, sy, say, syy]) in s.into_iter().enumerate() {
            let det = sw * saa - sa * sa;
            let (mut f, mut c) = (0.0, sy / sw);
            if det > 1e-12 * sw * saa {
                let f_ls = (sw * say - sa * sy) / det;
                if f_ls > 0.0 {
                    f = f_ls;
                    c = (saa * sy - sa * say) / det;
                }
            }
            chi2 +=
                syy - 2.0 * f * say - 2.0 * c * sy + f * f * saa + 2.0 * f * c * sa + c * c * sw;
            fs[b] = f;
            fb[b] = c;
        }
        Profile {
            chi2: chi2.max(0.0),
            fs,
            fb,
        }
    }

    fn profile(&self, theta: &[f64], buf: &mut Vec<f64>) -> Profile {
        self.amplifications(theta, buf);
        self.solve(buf)
    }

    fn chi2_flat(&self) -> f64 {
        self.w.iter().zip(&self.y).map(|(w, y)| w * y * y).sum()
    }

    fn bound_excess(&self, theta: &[f64]) -> f64 {
        let over = |x: f64, lo: f64, hi: f64| (lo - x).max(0.0) + (x - hi).max(0.0);
        let mut e = over(theta[0], self.t0_lo, self.t0_hi) / (self.t0_hi - self.t0_lo)
            + over(theta[1], -self.u0_max, self.u0_max)
            + over(theta[2], self.ln_te_lo, self.ln_te_hi);
        if theta.len() == 5 {
            e += over(theta[3], -self.pie_max, self.pie_max)
                + over(theta[4], -self.pie_max, self.pie_max);
        }
        e
    }

    fn clamp(&self, theta: &mut [f64]) {
        theta[0] = theta[0].clamp(self.t0_lo, self.t0_hi);
        theta[1] = theta[1].clamp(-self.u0_max, self.u0_max);
        theta[2] = theta[2].clamp(self.ln_te_lo, self.ln_te_hi);
        if theta.len() == 5 {
            theta[3] = theta[3].clamp(-self.pie_max, self.pie_max);
            theta[4] = theta[4].clamp(-self.pie_max, self.pie_max);
        }
    }

    /// Every k-th point (at most GRID_POINTS) plus the most significant points,
    /// so short spikes in dense light curves survive the thinning.
    fn coarse(&self) -> Problem {
        let n = self.n();
        let stride = n.div_ceil(GRID_POINTS).max(1);
        let mut idx: Vec<usize> = (0..n)
            .step_by(stride)
            .chain(self.most_significant(GRID_KEEP_SIGNIFICANT))
            .collect();
        idx.sort_unstable();
        idx.dedup();
        self.subset(&idx)
    }

    /// Indices of the `k` points furthest above their band mean, in units of σ.
    fn most_significant(&self, k: usize) -> Vec<usize> {
        let mut by_sig: Vec<usize> = (0..self.n()).collect();
        let sig = |i: usize| self.y[i] * self.w[i].sqrt();
        by_sig.sort_by(|&a, &b| sig(b).total_cmp(&sig(a)));
        by_sig.truncate(k);
        by_sig
    }

    fn offset_near(&self, t: f64) -> [f64; 2] {
        let i = (0..self.n())
            .min_by(|&a, &b| (self.t[a] - t).abs().total_cmp(&(self.t[b] - t).abs()))
            .unwrap_or(0);
        self.off[i]
    }
}

struct ProfileCost<'a> {
    problem: &'a Problem,
}

impl CostFunction for ProfileCost<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, theta: &Self::Param) -> Result<f64, ArgminError> {
        let excess = self.problem.bound_excess(theta);
        let mut clamped = theta.clone();
        self.problem.clamp(&mut clamped);
        let mut buf = Vec::with_capacity(self.problem.n());
        Ok(self.problem.profile(&clamped, &mut buf).chi2 + 1e6 * excess)
    }
}

fn nelder_mead(
    problem: &Problem,
    start: Vec<f64>,
    steps: &[f64],
    max_iters: u64,
) -> (Vec<f64>, f64) {
    let cost = ProfileCost { problem };
    let start_cost = cost.cost(&start).unwrap_or(f64::INFINITY);
    let mut simplex = vec![start.clone()];
    for (i, &h) in steps.iter().enumerate() {
        let mut v = start.clone();
        v[i] += h;
        simplex.push(v);
    }
    NelderMead::<Vec<f64>, f64>::new(simplex)
        // χ² differences far below 1 do not move the optimum meaningfully.
        .with_sd_tolerance(1e-3)
        .ok()
        .and_then(|solver| {
            Executor::new(cost, solver)
                .configure(|s| s.max_iters(max_iters))
                .run()
                .ok()
        })
        .and_then(|res| res.state().best_param.clone())
        .map(|mut p| {
            problem.clamp(&mut p);
            let c = ProfileCost { problem }.cost(&p).unwrap_or(f64::INFINITY);
            (p, c)
        })
        .filter(|(_, c)| *c <= start_cost)
        .unwrap_or((start, start_cost))
}

/// Nelder-Mead twice: a restart from the first optimum escapes a collapsed simplex.
fn refine(problem: &Problem, start: Vec<f64>, steps: &[f64]) -> (Vec<f64>, f64) {
    let (p, _) = nelder_mead(problem, start, steps, 600);
    nelder_mead(problem, p, steps, 300)
}

/// Refine every start on the thinned light curve, then polish the best few on
/// all points.
fn multistart(
    full: &Problem,
    coarse: &Problem,
    starts: Vec<Vec<f64>>,
    steps: impl Fn(&[f64]) -> Vec<f64> + Sync,
    n_polish: usize,
) -> (Vec<f64>, f64) {
    let mut buf = Vec::new();
    let mut found: Vec<(f64, Vec<f64>)> = starts
        .into_par_iter()
        .map(|mut s| {
            coarse.clamp(&mut s);
            refine(coarse, s.clone(), &steps(&s)).0
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|theta| (full.profile(&theta, &mut buf).chi2, theta))
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found
        .into_par_iter()
        .take(n_polish)
        .map(|(_, theta)| refine(full, theta.clone(), &steps(&theta)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((Vec::new(), f64::INFINITY))
}

// ---------------------------------------------------------------------------
// Fitting
// ---------------------------------------------------------------------------

/// The problem, each input band's index in it (None if dropped), each kept
/// band's weighted mean flux, and whether every kept band has parallax offsets.
type Built = (Problem, Vec<Option<usize>>, Vec<f64>, bool);

fn build_problem(bands: &[PsplBand], opts: &PsplFitOptions) -> Option<Built> {
    let mut t = Vec::new();
    let mut y = Vec::new();
    let mut w = Vec::new();
    let mut band = Vec::new();
    let mut off = Vec::new();
    let mut kept = vec![None; bands.len()];
    let mut means = Vec::new();
    let mut all_parallax = true;
    let mut nb = 0;
    for (k, b) in bands.iter().enumerate() {
        let n = b.times.len().min(b.flux.len()).min(b.flux_err.len());
        if b.parallax.as_ref().is_some_and(|p| p.len() < n) {
            return None;
        }
        let px = b.parallax.as_ref();
        let idx: Vec<usize> = (0..n)
            .filter(|&i| {
                b.times[i].is_finite()
                    && b.flux[i].is_finite()
                    && b.flux_err[i].is_finite()
                    && b.flux_err[i] > 0.0
                    && px.is_none_or(|p| p[i][0].is_finite() && p[i][1].is_finite())
            })
            .collect();
        if idx.len() < opts.min_band_points {
            continue;
        }
        all_parallax &= px.is_some();
        let wb: Vec<f64> = idx
            .iter()
            .map(|&i| 1.0 / (b.flux_err[i] * b.flux_err[i]))
            .collect();
        let mean = idx
            .iter()
            .zip(&wb)
            .map(|(&i, wi)| wi * b.flux[i])
            .sum::<f64>()
            / wb.iter().sum::<f64>();
        for (&i, wi) in idx.iter().zip(wb) {
            t.push(b.times[i]);
            y.push(b.flux[i] - mean);
            w.push(wi);
            band.push(nb);
            off.push(px.map_or([0.0, 0.0], |p| p[i]));
        }
        kept[k] = Some(nb);
        means.push(mean);
        nb += 1;
    }
    if nb == 0 || t.len() < 2 * nb + 4 {
        return None;
    }
    let (tmin, tmax) = t
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    let pad = (tmax - tmin).max(30.0);
    let problem = Problem {
        t,
        y,
        w,
        band,
        off,
        nb,
        t0_lo: tmin - pad,
        t0_hi: tmax + pad,
        ln_te_lo: opts.te_min.ln(),
        ln_te_hi: opts.te_max.ln(),
        u0_max: opts.u0_max,
        pie_max: opts.pie_max,
    };
    Some((problem, kept, means, all_parallax))
}

fn log_grid(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (lo.ln() + (hi / lo).ln() * i as f64 / (n - 1) as f64).exp())
        .collect()
}

const GRID_POINTS: usize = 500;
const GRID_KEEP_SIGNIFICANT: usize = 100;

/// Grid over (t0, u0, tE) without parallax, then Nelder-Mead from the best few.
fn fit_no_parallax(problem: &Problem, coarse: &Problem) -> (Vec<f64>, f64) {
    let (tmin, tmax) = problem
        .t
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    let span = (tmax - tmin).max(1e-3);
    let mut t0s: Vec<f64> = (0..=30)
        .map(|i| tmin - 0.2 * span + 1.4 * span * i as f64 / 30.0)
        .collect();
    t0s.extend(
        problem
            .most_significant(5)
            .into_iter()
            .map(|i| problem.t[i]),
    );

    let cadence = {
        let mut ts = problem.t.clone();
        ts.sort_by(f64::total_cmp);
        let mut d: Vec<f64> = ts
            .windows(2)
            .map(|w| w[1] - w[0])
            .filter(|&d| d > 0.0)
            .collect();
        d.sort_by(f64::total_cmp);
        d.get(d.len() / 2).copied().unwrap_or(1.0)
    };
    let te_lo = problem.ln_te_lo.exp().max(cadence);
    let te_hi = problem.ln_te_hi.exp().min(3.0 * span).max(te_lo * 2.0);
    let tes = log_grid(te_lo, te_hi, 12);
    let u0s = [0.01, 0.05, 0.15, 0.4, 0.8, 1.3];

    let mut buf = Vec::with_capacity(coarse.n());
    let mut grid: Vec<(f64, Vec<f64>)> = Vec::with_capacity(t0s.len() * tes.len() * u0s.len());
    for &t0 in &t0s {
        for &te in &tes {
            for &u0 in &u0s {
                let theta = vec![t0, u0, te.ln()];
                grid.push((coarse.profile(&theta, &mut buf).chi2, theta));
            }
        }
    }
    grid.sort_by(|a, b| a.0.total_cmp(&b.0));

    // The best grid point for each of a few distinct t0.
    let mut starts: Vec<Vec<f64>> = Vec::new();
    for (_, theta) in grid {
        if starts
            .iter()
            .all(|s| (s[0] - theta[0]).abs() > 0.5 * theta[2].exp().min(s[2].exp()))
        {
            starts.push(theta);
        }
        if starts.len() == 4 {
            break;
        }
    }
    let (mut theta, chi2) = multistart(
        problem,
        coarse,
        starts,
        |s| vec![0.2 * s[2].exp(), 0.1, 0.3],
        1,
    );
    if theta.is_empty() {
        return (vec![problem.t[0], 1.0, 1.0], f64::INFINITY);
    }
    theta[1] = theta[1].abs();
    (theta, chi2)
}

/// Starts from the no-parallax optimum moved into the barycentric frame for
/// each trial πE, so u(t) matches near the peak.
fn fit_parallax(problem: &Problem, coarse: &Problem, geo: &[f64]) -> (Vec<f64>, f64) {
    let (t0g, u0g, te) = (geo[0], geo[1].abs(), geo[2].exp());
    let p0 = problem.offset_near(t0g);
    let mut starts = Vec::new();
    for &mag in &[0.05, 0.5] {
        for k in 0..4 {
            let phi = std::f64::consts::FRAC_PI_4 * (2 * k + 1) as f64;
            let dir = [phi.cos(), phi.sin()];
            let c = [mag * p0[0], mag * p0[1]];
            let n_hat = u0_hat(dir, 1.0);
            let t0 = t0g - te * (c[0] * dir[0] + c[1] * dir[1]);
            for sign in [1.0, -1.0] {
                let u0 = sign * u0g + c[0] * n_hat[0] + c[1] * n_hat[1];
                starts.push(vec![t0, u0, geo[2], mag * dir[0], mag * dir[1]]);
            }
        }
    }
    let steps = |s: &[f64]| {
        vec![
            0.05 * s[2].exp(),
            0.05 + 0.1 * s[1].abs(),
            0.1,
            0.05 + 0.2 * s[3].abs(),
            0.05 + 0.2 * s[4].abs(),
        ]
    };
    let (theta, chi2) = multistart(problem, coarse, starts, steps, 2);
    if theta.is_empty() {
        (geo.to_vec(), f64::INFINITY)
    } else {
        (theta, chi2)
    }
}

/// Standard errors of the nonlinear parameters, and of (F_S, F_B) per band.
type Errors = (Vec<f64>, Vec<[Option<f64>; 2]>);

/// Fisher-matrix errors on (t0, u0_amp, tE[, piE_E, piE_N]) and each band's (F_S, F_B),
/// scaled up by the reduced χ² when it exceeds 1. A source flux held at its
/// F_S = 0 bound is fixed rather than fit, so it has no error.
fn parameter_errors(problem: &Problem, theta: &[f64], prof: &Profile) -> Option<Errors> {
    let n = problem.n();
    let k = theta.len();
    let te = theta[2].exp();
    // Steps in natural units; tE is perturbed through ln tE.
    let h = [1e-5 * te, 1e-5 * theta[1].abs().max(1e-2), 1e-5, 1e-5, 1e-5];
    let mut cols: Vec<Vec<f64>> = Vec::new();
    let (mut plus, mut minus) = (Vec::new(), Vec::new());
    for j in 0..k {
        let (mut tp, mut tm) = (theta.to_vec(), theta.to_vec());
        tp[j] += h[j];
        tm[j] -= h[j];
        problem.amplifications(&tp, &mut plus);
        problem.amplifications(&tm, &mut minus);
        // d/d tE = (1/tE) d/d ln tE.
        let scale = if j == 2 { 1.0 / te } else { 1.0 };
        cols.push(
            (0..n)
                .map(|i| prof.fs[problem.band[i]] * (plus[i] - minus[i]) / (2.0 * h[j]) * scale)
                .collect(),
        );
    }
    problem.amplifications(theta, &mut plus);
    let mut linear_cols = vec![[None, None]; problem.nb];
    for (b, slot) in linear_cols.iter_mut().enumerate() {
        let in_band = |i: usize| problem.band[i] == b;
        if prof.fs[b] > 0.0 {
            slot[0] = Some(cols.len());
            cols.push(
                (0..n)
                    .map(|i| if in_band(i) { plus[i] } else { 0.0 })
                    .collect(),
            );
        }
        slot[1] = Some(cols.len());
        cols.push((0..n).map(|i| if in_band(i) { 1.0 } else { 0.0 }).collect());
    }
    let p = cols.len();
    if n <= p {
        return None;
    }
    let mut fisher = vec![0.0; p * p];
    for a in 0..p {
        for b in a..p {
            let v: f64 = (0..n).map(|i| problem.w[i] * cols[a][i] * cols[b][i]).sum();
            fisher[a * p + b] = v;
            fisher[b * p + a] = v;
        }
    }
    let cov = spd_inverse(&fisher, p)?;
    let scale = (prof.chi2 / (n - p) as f64).max(1.0);
    let sd = |i: usize| (cov[i * p + i] * scale).max(0.0).sqrt();
    let nonlinear = (0..k).map(sd).collect();
    let linear = linear_cols
        .iter()
        .map(|c| [c[0].map(sd), c[1].map(sd)])
        .collect();
    Some((nonlinear, linear))
}

fn max_outlier_run(problem: &Problem, amp: &[f64], prof: &Profile) -> usize {
    let mut order: Vec<usize> = (0..problem.n()).collect();
    order.sort_by(|&a, &b| problem.t[a].total_cmp(&problem.t[b]));
    let (mut best, mut run, mut last_sign) = (0, 0, 0.0);
    for i in order {
        let b = problem.band[i];
        let r = (problem.y[i] - prof.fs[b] * amp[i] - prof.fb[b]) * problem.w[i].sqrt();
        let sign = if r > 3.0 {
            1.0
        } else if r < -3.0 {
            -1.0
        } else {
            0.0
        };
        run = if sign != 0.0 && sign == last_sign {
            run + 1
        } else if sign != 0.0 {
            1
        } else {
            0
        };
        last_sign = sign;
        best = best.max(run);
    }
    best
}

/// Fit a PSPL model to one event's bands. Returns None when no band has enough points.
pub fn fit_pspl(bands: &[PsplBand], opts: &PsplFitOptions) -> Option<PsplFitResult> {
    let (problem, kept, band_means, all_parallax) = build_problem(bands, opts)?;
    let chi2_flat = problem.chi2_flat();
    let coarse = problem.coarse();
    let (geo, chi2_geo) = fit_no_parallax(&problem, &coarse);

    let try_parallax =
        opts.fit_parallax && all_parallax && chi2_flat - chi2_geo >= opts.parallax_min_delta_chi2;
    let theta = if try_parallax {
        let (par, chi2_par) = fit_parallax(&problem, &coarse, &geo);
        if chi2_par < chi2_geo {
            par
        } else {
            geo.clone()
        }
    } else {
        geo.clone()
    };

    let mut buf = Vec::new();
    let prof = problem.profile(&theta, &mut buf);
    let outlier_run = max_outlier_run(&problem, &buf, &prof);
    let errors = parameter_errors(&problem, &theta, &prof);
    let err = |j: usize| errors.as_ref().map(|(e, _)| e[j]).filter(|x| x.is_finite());

    // F_B absorbs the band mean that build_problem subtracted.
    let band_fits = kept
        .iter()
        .map(|k| {
            k.map(|j| PsplBandFit {
                source_flux: prof.fs[j],
                source_flux_err: errors
                    .as_ref()
                    .and_then(|(_, l)| l[j][0])
                    .filter(|x| x.is_finite()),
                blend_flux: prof.fb[j] + band_means[j],
                blend_flux_err: errors
                    .as_ref()
                    .and_then(|(_, l)| l[j][1])
                    .filter(|x| x.is_finite()),
                n_points: problem.band.iter().filter(|&&b| b == j).count(),
            })
        })
        .collect();

    let params = params_of(&theta);
    let parallax = theta.len() == 5;
    Some(PsplFitResult {
        params,
        t0_err: err(0),
        u0_amp_err: err(1),
        te_err: err(2),
        pie_e_err: if parallax { err(3) } else { None },
        pie_n_err: if parallax { err(4) } else { None },
        parallax,
        bands: band_fits,
        peak_magnification: pspl_amplification(params.u0_amp.abs()),
        chi2: prof.chi2,
        chi2_no_parallax: chi2_geo,
        chi2_flat,
        n_points: problem.n(),
        n_params: theta.len() + 2 * problem.nb,
        max_outlier_run: outlier_run,
    })
}

/// `fit_pspl` over many events in parallel.
pub fn fit_pspl_batch(
    events: &[Vec<PsplBand>],
    opts: &PsplFitOptions,
) -> Vec<Option<PsplFitResult>> {
    events
        .par_iter()
        .map(|bands| fit_pspl(bands, opts))
        .collect()
}
