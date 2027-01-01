use lightcurve_fitting::{
    fit_pspl, fit_pspl_batch, parallax_offsets, pspl_amplification, pspl_magnification, PsplBand,
    PsplFitOptions, PsplParams,
};

const BULGE: (f64, f64) = (270.0, -29.0);

fn xorshift(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 11) as f64 / ((1u64 << 53) as f64)
}

fn normal(rng: &mut u64) -> f64 {
    let u1 = xorshift(rng).max(1e-15);
    let u2 = xorshift(rng);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Earth on a circular orbit, barycentric equatorial AU; MJD 60389.6 is an equinox.
fn earth_xyz(mjd: f64) -> [f64; 3] {
    let lam = 2.0 * std::f64::consts::PI * (mjd - 60389.6) / 365.25;
    let eps = 23.44f64.to_radians();
    let (x, y) = (-lam.cos(), -lam.sin());
    [x, y * eps.cos(), y * eps.sin()]
}

/// Nightly visits within an observing season around the bulge (Mar–Oct).
fn season_times(start: f64, days: f64, cadence: f64) -> Vec<f64> {
    let mut t = Vec::new();
    let mut x = start;
    while x < start + days {
        let doy = (x - 60310.0).rem_euclid(365.25);
        if (60.0..300.0).contains(&doy) {
            t.push(x);
        }
        x += cadence;
    }
    t
}

fn simulate(
    times: &[f64],
    params: &PsplParams,
    parallax: bool,
    fs: f64,
    fb: f64,
    err: f64,
    seed: u64,
) -> PsplBand {
    let mut rng = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1;
    let xyz: Vec<[f64; 3]> = times.iter().map(|&t| earth_xyz(t)).collect();
    let off = parallax_offsets(BULGE.0, BULGE.1, &xyz);
    let amp = pspl_magnification(times, params, parallax.then_some(off.as_slice()));
    PsplBand {
        times: times.to_vec(),
        flux: amp
            .iter()
            .map(|a| fs * a + fb + err * normal(&mut rng))
            .collect(),
        flux_err: vec![err; times.len()],
        parallax: Some(off),
    }
}

fn chi2_at(bands: &[PsplBand], p: &PsplParams) -> f64 {
    bands
        .iter()
        .map(|b| {
            let a = pspl_magnification(&b.times, p, b.parallax.as_deref());
            let w: Vec<f64> = b.flux_err.iter().map(|e| 1.0 / (e * e)).collect();
            let (mut sw, mut sa, mut saa, mut sy, mut say) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..a.len() {
                sw += w[i];
                sa += w[i] * a[i];
                saa += w[i] * a[i] * a[i];
                sy += w[i] * b.flux[i];
                say += w[i] * a[i] * b.flux[i];
            }
            let det = sw * saa - sa * sa;
            let fs = (sw * say - sa * sy) / det;
            let fb = (saa * sy - sa * say) / det;
            (0..a.len())
                .map(|i| w[i] * (b.flux[i] - fs * a[i] - fb).powi(2))
                .sum::<f64>()
        })
        .sum()
}

fn within(x: f64, truth: f64, tol: f64) -> bool {
    (x - truth).abs() <= tol
}

#[test]
fn amplification_closed_form() {
    assert!(within(pspl_amplification(1.0), 3.0 / 5f64.sqrt(), 1e-12));
    assert!(within(pspl_amplification(100.0), 1.0, 1e-7));
    assert!(pspl_amplification(0.0).is_finite());
}

#[test]
fn parallax_offsets_follow_bagle_axes() {
    // At (0, 0) East is +y and North is +z; P is the negated observer position.
    let p = parallax_offsets(
        0.0,
        0.0,
        &[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    );
    assert!(within(p[0][0], -1.0, 1e-12) && within(p[0][1], 0.0, 1e-12));
    assert!(within(p[1][0], 0.0, 1e-12) && within(p[1][1], -1.0, 1e-12));
    assert!(within(p[2][0], 0.0, 1e-12) && within(p[2][1], 0.0, 1e-12));
}

#[test]
fn zero_parallax_matches_no_parallax_model() {
    let t: Vec<f64> = (0..200).map(|i| 60400.0 + i as f64).collect();
    let off = parallax_offsets(
        BULGE.0,
        BULGE.1,
        &t.iter().map(|&x| earth_xyz(x)).collect::<Vec<_>>(),
    );
    let p = PsplParams {
        t0: 60500.0,
        u0_amp: -0.3,
        te: 25.0,
        pie_e: 0.0,
        pie_n: 0.0,
    };
    let a = pspl_magnification(&t, &p, Some(&off));
    let b = pspl_magnification(&t, &PsplParams { u0_amp: 0.3, ..p }, None);
    for (x, y) in a.iter().zip(&b) {
        assert!(within(*x, *y, 1e-12));
    }
}

#[test]
fn recovers_event_without_parallax() {
    let truth = PsplParams {
        t0: 60520.0,
        u0_amp: 0.2,
        te: 30.0,
        pie_e: 0.0,
        pie_n: 0.0,
    };
    let tg = season_times(60400.0, 300.0, 2.0);
    let tr: Vec<f64> = tg.iter().map(|t| t + 0.04).collect();
    let bands = vec![
        simulate(&tg, &truth, false, 100.0, 50.0, 2.0, 1),
        simulate(&tr, &truth, false, 150.0, 20.0, 2.0, 2),
    ];
    let opts = PsplFitOptions {
        fit_parallax: false,
        ..Default::default()
    };
    let r = fit_pspl(&bands, &opts).expect("fit");
    assert!(!r.parallax);
    let p = r.params;
    assert!(
        within(p.t0, truth.t0, 4.0 * r.t0_err.unwrap()),
        "t0 {} ± {:?}",
        p.t0,
        r.t0_err
    );
    assert!(
        within(p.u0_amp, truth.u0_amp, 4.0 * r.u0_amp_err.unwrap()),
        "u0 {} ± {:?}",
        p.u0_amp,
        r.u0_amp_err
    );
    assert!(
        within(p.te, truth.te, 4.0 * r.te_err.unwrap()),
        "tE {} ± {:?}",
        p.te,
        r.te_err
    );
    let g = r.bands[0].as_ref().unwrap();
    assert!(within(
        g.source_flux,
        100.0,
        4.0 * g.source_flux_err.unwrap()
    ));
    assert!(within(g.b_sff(), 100.0 / 150.0, 0.05));
    assert!(r.reduced_chi2() < 1.3, "reduced chi2 {}", r.reduced_chi2());
    assert!(r.delta_chi2() > 1000.0);
    assert!(r.max_outlier_run < 3);
}

#[test]
fn recovers_parallax_from_a_long_event() {
    let truth = PsplParams {
        t0: 60560.0,
        u0_amp: 0.3,
        te: 120.0,
        pie_e: 0.15,
        pie_n: -0.10,
    };
    let t = season_times(60380.0, 500.0, 1.0);
    let bands = vec![simulate(&t, &truth, true, 200.0, 100.0, 2.0, 3)];
    let r = fit_pspl(&bands, &PsplFitOptions::default()).expect("fit");
    assert!(r.parallax);
    assert!(
        r.chi2_no_parallax - r.chi2 > 100.0,
        "Δχ² {}",
        r.chi2_no_parallax - r.chi2
    );
    assert!(r.reduced_chi2() < 1.2, "reduced chi2 {}", r.reduced_chi2());
    // Near the ecliptic the u0 → −u0, πE,⊥ → −πE,⊥ twin fits about as well, so
    // require a χ² no worse than the truth and compare what the twin shares.
    assert!(
        r.chi2 <= chi2_at(&bands, &truth) + 1e-6,
        "chi2 {} vs truth {}",
        r.chi2,
        chi2_at(&bands, &truth)
    );
    let p = r.params;
    assert!(
        within(p.pie_e.hypot(p.pie_n), truth.pie_e.hypot(truth.pie_n), 0.04),
        "piE {:?}",
        p
    );
    assert!(within(p.te, truth.te, 6.0), "tE {}", p.te);
}

#[test]
fn drops_parallax_that_does_not_improve_the_fit() {
    let truth = PsplParams {
        t0: 60500.0,
        u0_amp: 0.2,
        te: 25.0,
        pie_e: 0.0,
        pie_n: 0.0,
    };
    let t = season_times(60400.0, 200.0, 1.0);
    for seed in 0..20 {
        let bands = vec![simulate(&t, &truth, false, 100.0, 50.0, 2.0, 100 + seed)];
        let r = fit_pspl(&bands, &PsplFitOptions::default()).expect("fit");
        assert!(!r.parallax, "seed {seed}: piE {:?}", r.params);
        assert_eq!(r.chi2, r.chi2_no_parallax);
        assert!(
            within(r.params.u0_amp, 0.2, 4.0 * r.u0_amp_err.unwrap()),
            "seed {seed}: u0 {} ± {:?}",
            r.params.u0_amp,
            r.u0_amp_err
        );
    }
}

#[test]
fn parallax_fit_reaches_the_best_chi2_in_every_direction() {
    let t = season_times(60380.0, 700.0, 1.0);
    for k in 0..16 {
        let phi = std::f64::consts::PI * k as f64 / 8.0;
        let truth = PsplParams {
            t0: 60510.0,
            u0_amp: if k % 2 == 0 { 0.45 } else { -0.45 },
            te: 150.0,
            pie_e: 0.15 * phi.cos(),
            pie_n: 0.15 * phi.sin(),
        };
        let bands = vec![simulate(&t, &truth, true, 1000.0, 100.0, 5.0, 200 + k)];
        let r = fit_pspl(&bands, &PsplFitOptions::default()).expect("fit");
        assert!(r.parallax);
        // The same χ² from the public model checks the conversion to BAGLE's parameters.
        assert!(
            within(chi2_at(&bands, &r.params), r.chi2, 1e-3),
            "{k}: model {} vs fit {}",
            chi2_at(&bands, &r.params),
            r.chi2
        );
        assert!(
            r.chi2 <= chi2_at(&bands, &truth) + 1.0,
            "{k}: chi2 {} vs truth {}",
            r.chi2,
            chi2_at(&bands, &truth)
        );
        let seen = pspl_magnification(&t, &r.params, bands[0].parallax.as_deref())
            .into_iter()
            .fold(0.0, f64::max);
        assert!(
            within(r.peak_magnification / seen, 1.0, 0.01),
            "{k}: peak {} vs {seen} along the path",
            r.peak_magnification
        );
    }
}

#[test]
fn difference_flux_puts_reference_into_blend() {
    let truth = PsplParams {
        t0: 60500.0,
        u0_amp: 0.1,
        te: 15.0,
        pie_e: 0.0,
        pie_n: 0.0,
    };
    let t = season_times(60400.0, 200.0, 1.0);
    let mut band = simulate(&t, &truth, false, 80.0, 40.0, 1.5, 4);
    band.flux.iter_mut().for_each(|f| *f -= 120.0);
    let opts = PsplFitOptions {
        fit_parallax: false,
        ..Default::default()
    };
    let r = fit_pspl(&[band], &opts).expect("fit");
    let b = r.bands[0].as_ref().unwrap();
    assert!(
        within(b.source_flux, 80.0, 4.0 * b.source_flux_err.unwrap()),
        "F_S {}",
        b.source_flux
    );
    assert!(
        within(b.blend_flux, -80.0, 4.0 * b.blend_flux_err.unwrap()),
        "F_B {}",
        b.blend_flux
    );
}

#[test]
fn flat_light_curve_has_small_delta_chi2() {
    let t = season_times(60400.0, 300.0, 2.0);
    let mut rng = 7u64 | 1;
    let band = PsplBand {
        flux: t.iter().map(|_| 100.0 + 2.0 * normal(&mut rng)).collect(),
        flux_err: vec![2.0; t.len()],
        times: t,
        parallax: None,
    };
    let r = fit_pspl(&[band], &PsplFitOptions::default()).expect("fit");
    assert!(r.delta_chi2() < 30.0, "Δχ² {}", r.delta_chi2());
    assert!(!r.parallax);
}

#[test]
fn drops_short_bands_and_rejects_empty_input() {
    let truth = PsplParams {
        t0: 60500.0,
        u0_amp: 0.2,
        te: 20.0,
        pie_e: 0.0,
        pie_n: 0.0,
    };
    let t = season_times(60400.0, 200.0, 2.0);
    let short = PsplBand {
        times: vec![60450.0, 60451.0],
        flux: vec![1.0, 1.0],
        flux_err: vec![0.1, 0.1],
        parallax: None,
    };
    let r = fit_pspl(
        &[
            short.clone(),
            simulate(&t, &truth, false, 50.0, 10.0, 1.0, 5),
        ],
        &PsplFitOptions::default(),
    )
    .expect("fit");
    assert!(r.bands[0].is_none() && r.bands[1].is_some());
    assert!(fit_pspl(&[short], &PsplFitOptions::default()).is_none());
}

#[test]
fn batch_matches_single_fits() {
    let truth = PsplParams {
        t0: 60500.0,
        u0_amp: 0.3,
        te: 20.0,
        pie_e: 0.0,
        pie_n: 0.0,
    };
    let t = season_times(60400.0, 200.0, 2.0);
    let events: Vec<Vec<PsplBand>> = (0..4)
        .map(|s| vec![simulate(&t, &truth, false, 50.0, 10.0, 1.0, 10 + s)])
        .collect();
    let opts = PsplFitOptions {
        fit_parallax: false,
        ..Default::default()
    };
    let batch = fit_pspl_batch(&events, &opts);
    for (e, b) in events.iter().zip(&batch) {
        let single = fit_pspl(e, &opts).unwrap();
        assert!(within(b.as_ref().unwrap().chi2, single.chi2, 1e-9));
    }
}
