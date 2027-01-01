use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};
use pythonize::pythonize;

use ::lightcurve_fitting::{
    build_flux_bands as rs_build_flux_bands, build_raw_flux_bands as rs_build_raw_flux_bands,
    build_mag_bands as rs_build_mag_bands,
    eval_model_flux as rs_eval_model_flux, fit_batch_fast as rs_fit_batch_fast,
    fit_batch_parametric as rs_fit_batch_parametric,
    fit_nonparametric as rs_fit_nonparametric,
    fit_nonparametric_with_opts as rs_fit_nonparametric_with_opts,
    fit_parametric as rs_fit_parametric,
    fit_parametric_model as rs_fit_parametric_model,
    fit_parametric_multiband as rs_fit_parametric_multiband,
    fit_thermal as rs_fit_thermal, fit_gp_predict as rs_fit_gp_predict,
    fit_gp_2d_with_thermal as rs_fit_gp_2d_with_thermal,
    metzger_kn_mags as rs_metzger_kn_mags,
    extract_features as rs_extract_features,
    extract_features_batch as rs_extract_features_batch,
    fit_flares as rs_fit_flares, fit_flares_batch as rs_fit_flares_batch,
    flare_model as rs_flare_model, FlareComponent, FlareFitOptions,
    fit_pspl as rs_fit_pspl, parallax_offsets as rs_parallax_offsets,
    pspl_magnification as rs_pspl_magnification, PsplBand, PsplFitOptions, PsplParams,
    BandData, FastFitResult, SviModelName, UncertaintyMethod,
};

// ---------------------------------------------------------------------------
// Opaque band-data wrapper
// ---------------------------------------------------------------------------

/// Opaque wrapper around per-band photometry data.
///
/// Construct via `build_mag_bands()`, `build_flux_bands()`, or
/// `BandDataMap.from_dict()`.
#[pyclass(name = "BandDataMap")]
#[derive(Clone)]
pub struct PyBandDataMap {
    inner: HashMap<String, BandData>,
}

#[pymethods]
impl PyBandDataMap {
    /// Create from a Python dict of ``{band_name: (times, values, errors)}``.
    ///
    /// Each value can be a tuple or list of three equal-length sequences of floats.
    #[classmethod]
    fn from_dict(_cls: &Bound<'_, PyType>, dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut map = HashMap::new();
        for (key, value) in dict.iter() {
            let band_name: String = key.extract()?;
            let (times, values, errors): (Vec<f64>, Vec<f64>, Vec<f64>) = value.extract()?;
            map.insert(
                band_name,
                BandData {
                    times,
                    values,
                    errors,
                },
            );
        }
        Ok(Self { inner: map })
    }

    /// Convert to a Python dict of ``{band_name: (times, values, errors)}``.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, data) in &self.inner {
            let t = PyList::new(py, &data.times)?;
            let v = PyList::new(py, &data.values)?;
            let e = PyList::new(py, &data.errors)?;
            let tuple = PyTuple::new(py, [t.into_any(), v.into_any(), e.into_any()])?;
            dict.set_item(name, tuple)?;
        }
        Ok(dict)
    }

    /// Number of bands.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        let mut bands: Vec<&str> = self.inner.keys().map(|s| s.as_str()).collect();
        bands.sort();
        format!("BandDataMap(bands={:?})", bands)
    }
}

// ---------------------------------------------------------------------------
// Band construction helpers
// ---------------------------------------------------------------------------

/// Build per-band magnitude data from flat photometry arrays.
///
/// Groups observations by band name and converts times to relative days
/// (from minimum JD). Non-finite values are dropped.
#[pyfunction]
fn build_mag_bands(
    times: Vec<f64>,
    mags: Vec<f64>,
    mag_errs: Vec<f64>,
    bands: Vec<String>,
) -> PyResult<PyBandDataMap> {
    let inner = rs_build_mag_bands(&times, &mags, &mag_errs, &bands);
    Ok(PyBandDataMap { inner })
}

/// Build per-band flux data from flat magnitude arrays.
///
/// Like `build_mag_bands` but converts magnitudes to flux (ZP = 23.9).
#[pyfunction]
fn build_flux_bands(
    times: Vec<f64>,
    mags: Vec<f64>,
    mag_errs: Vec<f64>,
    bands: Vec<String>,
) -> PyResult<PyBandDataMap> {
    let inner = rs_build_flux_bands(&times, &mags, &mag_errs, &bands);
    Ok(PyBandDataMap { inner })
}

/// Build per-band flux data from raw (already linear) flux arrays.
///
/// Use when flux values are already in linear units (not magnitudes).
#[pyfunction]
fn build_raw_flux_bands(
    times: Vec<f64>,
    fluxes: Vec<f64>,
    flux_errs: Vec<f64>,
    bands: Vec<String>,
) -> PyResult<PyBandDataMap> {
    let inner = rs_build_raw_flux_bands(&times, &fluxes, &flux_errs, &bands);
    Ok(PyBandDataMap { inner })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn parse_uncertainty_method(method: &str) -> PyResult<UncertaintyMethod> {
    match method.to_lowercase().as_str() {
        "svi" => Ok(UncertaintyMethod::Svi),
        "laplace" => Ok(UncertaintyMethod::Laplace),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown uncertainty method '{}'. Expected 'svi' or 'laplace'.",
            other
        ))),
    }
}

fn parse_model_name(name: &str) -> PyResult<SviModelName> {
    match name {
        "Bazin" | "bazin" => Ok(SviModelName::Bazin),
        "Villar" | "villar" => Ok(SviModelName::Villar),
        "MetzgerKN" | "metzgerkn" => Ok(SviModelName::MetzgerKN),
        "Tde" | "tde" | "TDE" => Ok(SviModelName::Tde),
        "Arnett" | "arnett" => Ok(SviModelName::Arnett),
        "Magnetar" | "magnetar" => Ok(SviModelName::Magnetar),
        "ShockCooling" | "shockcooling" => Ok(SviModelName::ShockCooling),
        "Afterglow" | "afterglow" => Ok(SviModelName::Afterglow),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Unknown model '{}'. Expected one of: Bazin, Villar, Tde, Arnett, \
             Magnetar, ShockCooling, Afterglow, MetzgerKN.",
            other
        ))),
    }
}

// ---------------------------------------------------------------------------
// Individual fitters
// ---------------------------------------------------------------------------

/// Fit nonparametric GP models to all bands.
///
/// Returns a list of dicts, one per band, containing GP-derived features
/// (peak_mag, rise_time, decay_time, FWHM, derivatives, etc.).
///
/// Args:
///     bands: Magnitude-space band data.
///     max_subsample: Maximum number of points for the dense GP subsample
///         (default 25). Only affects bands with >100 observations that use
///         the sparse FITC approximation — controls the secondary DenseGP
///         used for thermal reuse.
#[pyfunction]
#[pyo3(signature = (bands, max_subsample=25))]
fn fit_nonparametric(py: Python<'_>, bands: &PyBandDataMap, max_subsample: usize) -> PyResult<PyObject> {
    let inner = bands.inner.clone();
    let results = py.allow_threads(|| {
        let (results, _gps) = rs_fit_nonparametric_with_opts(&inner, max_subsample);
        results
    });
    Ok(pythonize(py, &results)?.unbind())
}

/// Fit parametric lightcurve models (Bazin, Villar, TDE, etc.) to all bands.
///
/// **Input must be flux data** (from `build_flux_bands`).
///
/// Args:
///     bands: Flux-space band data.
///     fit_all_models: If True, return per-model chi2 and parameters for
///         every model, not just the best.
///
/// Returns a list of dicts, one per band.
#[pyfunction]
#[pyo3(signature = (bands, fit_all_models=false, method="svi"))]
fn fit_parametric(
    py: Python<'_>,
    bands: &PyBandDataMap,
    fit_all_models: bool,
    method: &str,
) -> PyResult<PyObject> {
    let method = parse_uncertainty_method(method)?;
    let inner = bands.inner.clone();
    let results = py.allow_threads(|| rs_fit_parametric(&inner, fit_all_models, method));
    Ok(pythonize(py, &results)?.unbind())
}

/// Fit a specific parametric model to per-band flux data.
///
/// Like `fit_parametric` but forces a single model instead of running
/// BIC model selection across all models.
///
/// Args:
///     bands: Band data from `build_flux_bands()` or `build_mag_bands()`.
///     model: Model name string (e.g. ``"Villar"``, ``"Bazin"``, ``"Tde"``).
///     fit_all_models: If true, also report chi² for all other models.
///     method: ``"svi"`` or ``"laplace"``.
///
/// Returns a list of dicts, one per band.
#[pyfunction]
#[pyo3(signature = (bands, model, fit_all_models=false, method="svi"))]
fn fit_parametric_model(
    py: Python<'_>,
    bands: &PyBandDataMap,
    model: &str,
    fit_all_models: bool,
    method: &str,
) -> PyResult<PyObject> {
    let method = parse_uncertainty_method(method)?;
    let model_name = parse_model_name(model)?;
    let inner = bands.inner.clone();
    let results = py.allow_threads(|| rs_fit_parametric_model(&inner, fit_all_models, method, Some(model_name)));
    Ok(pythonize(py, &results)?.unbind())
}

/// Joint multi-band Villar fit with relative priors between bands.
///
/// Fits all bands simultaneously using the Villar model, with a shared t0
/// and band-to-band relative priors from de Soto et al. 2024 (superphot+).
/// The reference band (most observations) gets the full Villar params;
/// other bands are parameterized as offsets.
///
/// Args:
///     bands: Band data from `build_flux_bands()` or `build_mag_bands()`.
///     method: ``"svi"`` or ``"laplace"``.
///
/// Returns a list of dicts, one per band.
#[pyfunction]
#[pyo3(signature = (bands, method="svi"))]
fn fit_parametric_multiband(
    py: Python<'_>,
    bands: &PyBandDataMap,
    method: &str,
) -> PyResult<PyObject> {
    let method = parse_uncertainty_method(method)?;
    let inner = bands.inner.clone();
    let results = py.allow_threads(|| rs_fit_parametric_multiband(&inner, method));
    Ok(pythonize(py, &results)?.unbind())
}

/// Fit a blackbody temperature model to cross-band color differences.
///
/// Returns a dict with temperature and cooling-rate estimates, or None if
/// there are fewer than two photometric bands.
#[pyfunction]
fn fit_thermal(py: Python<'_>, bands: &PyBandDataMap) -> PyResult<PyObject> {
    let inner = bands.inner.clone();
    let result = py.allow_threads(|| rs_fit_thermal(&inner, None));
    Ok(pythonize(py, &result)?.unbind())
}

/// Combined nonparametric + thermal fitting that reuses GP fits internally.
///
/// Equivalent to calling `fit_nonparametric` followed by `fit_thermal`, but
/// avoids refitting the reference-band GP for the thermal step.
///
/// Returns a dict with ``"nonparametric"`` (list of dicts) and ``"thermal"``
/// (dict or None) keys.
#[pyfunction]
#[pyo3(signature = (bands, max_subsample=25))]
fn fit_fast(py: Python<'_>, bands: &PyBandDataMap, max_subsample: usize) -> PyResult<PyObject> {
    let inner = bands.inner.clone();
    let result = py.allow_threads(|| {
        let (nonpar, gps) = rs_fit_nonparametric_with_opts(&inner, max_subsample);
        let thermal = rs_fit_thermal(&inner, Some(&gps));
        FastFitResult {
            nonparametric: nonpar,
            thermal,
        }
    });
    Ok(pythonize(py, &result)?.unbind())
}

// ---------------------------------------------------------------------------
// Model evaluation
// ---------------------------------------------------------------------------

/// Evaluate a parametric model at the given times.
///
/// Args:
///     model: Model name string (e.g. ``"Bazin"``, ``"Villar"``).
///         Pass ``result['model']`` from a ``fit_parametric`` result.
///     params: Internal (transformed) parameter vector.
///         Pass ``result['pso_params']`` or ``result['svi_mu']`` directly.
///     times: Time values (relative days) at which to evaluate.
///
/// Returns a list of predicted flux values, one per time point. For
/// ``"MetzgerKN"``, multiply by ``result['pso_flux_scale']`` or
/// ``result['svi_flux_scale']`` (matching the params passed) to get the
/// flux the fit used.
#[pyfunction]
fn eval_model(model: &str, params: Vec<f64>, times: Vec<f64>) -> PyResult<Vec<f64>> {
    let m: SviModelName = serde_json::from_value(serde_json::Value::String(model.to_string()))
        .map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown model '{}'. Expected one of: Bazin, Villar, MetzgerKN, Tde, Arnett, Magnetar, ShockCooling, Afterglow",
                model
            ))
        })?;
    Ok(rs_eval_model_flux(m, &params, &times))
}

// ---------------------------------------------------------------------------
// Batch fitters
// ---------------------------------------------------------------------------

/// Batch nonparametric + thermal fitting for multiple sources (parallel).
///
/// Args:
///     sources: List of `BandDataMap` objects.
///
/// Returns a list of dicts (one per source), each containing
/// ``"nonparametric"`` and ``"thermal"`` keys.
#[pyfunction]
fn fit_batch_fast(py: Python<'_>, sources: Vec<PyBandDataMap>) -> PyResult<PyObject> {
    let inner: Vec<HashMap<String, BandData>> = sources.into_iter().map(|s| s.inner).collect();
    let results = py.allow_threads(|| rs_fit_batch_fast(&inner));
    Ok(pythonize(py, &results)?.unbind())
}

/// Batch parametric fitting for multiple sources (parallel).
///
/// Args:
///     sources: List of `BandDataMap` objects (flux data).
///     fit_all_models: If True, return all model fits per band.
///
/// Returns a list of (list of dicts), one inner list per source.
#[pyfunction]
#[pyo3(signature = (sources, fit_all_models=false, method="svi"))]
fn fit_batch_parametric(
    py: Python<'_>,
    sources: Vec<PyBandDataMap>,
    fit_all_models: bool,
    method: &str,
) -> PyResult<PyObject> {
    let method = parse_uncertainty_method(method)?;
    let inner: Vec<HashMap<String, BandData>> = sources.into_iter().map(|s| s.inner).collect();
    let results = py.allow_threads(|| rs_fit_batch_parametric(&inner, fit_all_models, method));
    Ok(pythonize(py, &results)?.unbind())
}

// ---------------------------------------------------------------------------
// GP prediction
// ---------------------------------------------------------------------------

/// Fit a Gaussian Process to training data and predict at query points.
///
/// Performs a grid search over amplitude and lengthscale candidates, using
/// the mean squared measurement error as the GP alpha parameter.
///
/// Args:
///     train_times: Training time values.
///     train_values: Training observed values (magnitudes).
///     train_errors: Training measurement errors (mag errors).
///     query_times: Times at which to predict.
///     amp_candidates: Amplitude values to try in grid search.
///     ls_candidates: Lengthscale values to try in grid search.
///     snr_threshold: If set, exclude points with flux SNR below this
///         value before fitting (default: None = keep all points).
///         A typical value is 3.0.
///
/// Returns a tuple of (predictions, std_devs) or None if fitting fails.
#[pyfunction]
#[pyo3(signature = (train_times, train_values, train_errors, query_times, amp_candidates, ls_candidates, snr_threshold=None))]
fn fit_gp_predict(
    py: Python<'_>,
    train_times: Vec<f64>,
    train_values: Vec<f64>,
    train_errors: Vec<f64>,
    query_times: Vec<f64>,
    amp_candidates: Vec<f64>,
    ls_candidates: Vec<f64>,
    snr_threshold: Option<f64>,
) -> PyResult<Option<(Vec<f64>, Vec<f64>)>> {
    let result = py.allow_threads(|| {
        rs_fit_gp_predict(
            &train_times,
            &train_values,
            &train_errors,
            &query_times,
            &amp_candidates,
            &ls_candidates,
            snr_threshold,
        )
    });
    Ok(result)
}

// ---------------------------------------------------------------------------
// Kilonova model
// ---------------------------------------------------------------------------

/// Evaluate the Metzger kilonova model in physical magnitude space.
///
/// Unlike `eval_model("MetzgerKN", ...)` which returns normalized flux,
/// this evaluates the full physical model and returns AB magnitudes per band.
///
/// Args:
///     params: Physical parameters [log10(M_ej/Msun), log10(v_ej/c),
///         log10(kappa), t0_offset].
///     times: Observation times (days).
///     band_frequencies: List of (band_name, frequency_hz) tuples, e.g.
///         [("g", 6.3e14), ("r", 4.7e14), ("i", 3.9e14)].
///     d_l_cm: Luminosity distance in cm.
///
/// Returns a dict of ``{band_name: [mag_values]}``.
#[pyfunction]
fn metzger_kn_mags(
    py: Python<'_>,
    params: Vec<f64>,
    times: Vec<f64>,
    band_frequencies: Vec<(String, f64)>,
    d_l_cm: f64,
) -> PyResult<PyObject> {
    let bands: Vec<(&str, f64)> = band_frequencies.iter().map(|(n, f)| (n.as_str(), *f)).collect();
    let result = py.allow_threads(|| rs_metzger_kn_mags(&params, &times, &bands, d_l_cm));
    Ok(pythonize(py, &result)?.unbind())
}

/// Options shared by `fit_kilonova` and `fit_kilonova_batch`.
#[allow(clippy::too_many_arguments)]
fn kilonova_options(
    t_exp: Option<f64>,
    t_exp_window: f64,
    t_last_nondet: Option<f64>,
    distance_modulus: Option<f64>,
    sys_err: f64,
    prior_inflate: f64,
    prior: Option<&Bound<'_, PyAny>>,
    max_days: Option<f64>,
) -> PyResult<::lightcurve_fitting::KilonovaOptions> {
    let prior = match prior {
        Some(p) => Some(pythonize::depythonize::<::lightcurve_fitting::KilonovaPrior>(p)?),
        None => None,
    };
    Ok(::lightcurve_fitting::KilonovaOptions { t_exp, t_exp_window, t_last_nondet, distance_modulus, sys_err, prior_inflate, prior, max_days })
}

/// Fit the chromatic blackbody kilonova model to magnitude bands.
///
/// log10 L = log_l1 + a1 x + a2 x^2 and log10 T = log_t1 - beta x with
/// x = log10(t - t_exp); band magnitudes add fixed offsets learned from the
/// POSSIS Bu2019 grid. The light curve is fit once freely and once held to the
/// grid prior; `prior_cost` is the chi2 increase from the prior.
///
/// Args:
///     bands: Magnitude BandDataMap (from `build_mag_bands`).
///     t_exp: Fixed explosion time in the bands' time frame, or None to fit it
///         within `t_exp_window` days before the first point.
///     t_exp_window: Search window for a free explosion time (days).
///     t_last_nondet: Time of the last non-detection before the first point;
///         a free explosion time is kept after it.
///     distance_modulus: If given, magnitudes are made absolute and log_l1
///         joins the prior.
///     sys_err: Systematic error (mag) added in quadrature.
///     prior_inflate: Factor on the prior standard deviations.
///     prior: Optional dict with "weights", "means" (5-vectors) and "covs"
///         (5x5) of a Gaussian mixture on (log_l1, a1, a2, log_t1, beta), used
///         in place of the built-in prior (see `kilonova_default_prior`).
///     max_days: Use only points within this many days after the first point.
///
/// Returns a dict, or None with fewer than three usable points or an invalid prior.
#[pyfunction]
#[pyo3(signature = (bands, t_exp=None, t_exp_window=3.0, t_last_nondet=None, distance_modulus=None, sys_err=0.1, prior_inflate=1.5, prior=None, max_days=None))]
fn fit_kilonova(
    py: Python<'_>,
    bands: &PyBandDataMap,
    t_exp: Option<f64>,
    t_exp_window: f64,
    t_last_nondet: Option<f64>,
    distance_modulus: Option<f64>,
    sys_err: f64,
    prior_inflate: f64,
    prior: Option<&Bound<'_, PyAny>>,
    max_days: Option<f64>,
) -> PyResult<PyObject> {
    let inner = bands.inner.clone();
    let opts = kilonova_options(t_exp, t_exp_window, t_last_nondet, distance_modulus, sys_err, prior_inflate, prior, max_days)?;
    let result = py.allow_threads(|| ::lightcurve_fitting::fit_kilonova(&inner, &opts));
    Ok(pythonize(py, &result)?.unbind())
}

/// `fit_kilonova` over a list of BandDataMap objects in parallel.
#[pyfunction]
#[pyo3(signature = (sources, t_exp=None, t_exp_window=3.0, t_last_nondet=None, distance_modulus=None, sys_err=0.1, prior_inflate=1.5, prior=None, max_days=None))]
fn fit_kilonova_batch(
    py: Python<'_>,
    sources: Vec<PyBandDataMap>,
    t_exp: Option<f64>,
    t_exp_window: f64,
    t_last_nondet: Option<f64>,
    distance_modulus: Option<f64>,
    sys_err: f64,
    prior_inflate: f64,
    prior: Option<&Bound<'_, PyAny>>,
    max_days: Option<f64>,
) -> PyResult<PyObject> {
    let inner: Vec<HashMap<String, BandData>> = sources.into_iter().map(|s| s.inner).collect();
    let opts = kilonova_options(t_exp, t_exp_window, t_last_nondet, distance_modulus, sys_err, prior_inflate, prior, max_days)?;
    let results = py.allow_threads(move || ::lightcurve_fitting::fit_kilonova_batch(&inner, &opts));
    Ok(pythonize(py, &results)?.unbind())
}

/// The built-in kilonova prior as a dict of "weights", "means" and "covs".
#[pyfunction]
fn kilonova_default_prior(py: Python<'_>) -> PyResult<PyObject> {
    Ok(pythonize(py, &::lightcurve_fitting::KilonovaPrior::default())?.unbind())
}

/// Absolute AB magnitudes of the chromatic blackbody kilonova model.
///
/// Args:
///     params: [log_l1, a1, a2, log_t1, beta].
///     times: Days since explosion.
///     band: Band name, e.g. "ztfg", "lsstr", "ps1::i", "2massj".
#[pyfunction]
fn kilonova_mags(params: Vec<f64>, times: Vec<f64>, band: &str) -> PyResult<Vec<f64>> {
    if params.len() != 5 {
        return Err(pyo3::exceptions::PyValueError::new_err("params must have 5 elements"));
    }
    ::lightcurve_fitting::kilonova_mags(&params, &times, band)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("unsupported band: {band}")))
}

// ---------------------------------------------------------------------------
// Batch nonparametric
// ---------------------------------------------------------------------------

/// Batch nonparametric GP fitting for multiple sources (parallel).
///
/// Like `fit_batch_fast` but without the thermal step.
///
/// Args:
///     sources: List of `BandDataMap` objects (magnitude data).
///
/// Returns a list of (list of dicts), one inner list per source.
#[pyfunction]
fn fit_batch_nonparametric(py: Python<'_>, sources: Vec<PyBandDataMap>) -> PyResult<PyObject> {
    let inner: Vec<HashMap<String, BandData>> = sources.into_iter().map(|s| s.inner).collect();
    let results: Vec<Vec<::lightcurve_fitting::NonparametricBandResult>> = py.allow_threads(|| {
        use rayon::prelude::*;
        inner.par_iter()
            .map(|bands| {
                let (results, _gps) = rs_fit_nonparametric(bands);
                results
            })
            .collect()
    });
    Ok(pythonize(py, &results)?.unbind())
}

// ---------------------------------------------------------------------------
// 2D GP
// ---------------------------------------------------------------------------

/// Fit a 2D GP (time x wavelength) to multi-band magnitude data and extract
/// blackbody temperature evolution from the resulting SED surface.
///
/// Returns a dict with "gp" (GP hyperparameters and diagnostics) and "thermal"
/// (temperature evolution) sub-dicts, or None if insufficient data.
#[pyfunction]
#[pyo3(signature = (bands, n_time_steps=50))]
fn fit_gp_2d(py: Python<'_>, bands: &PyBandDataMap, n_time_steps: usize) -> PyResult<PyObject> {
    let result = py.allow_threads(|| rs_fit_gp_2d_with_thermal(&bands.inner, n_time_steps));
    match result {
        Some((gp_result, thermal_result)) => {
            let dict = PyDict::new(py);
            dict.set_item("gp", pythonize(py, &gp_result)?)?;
            dict.set_item("thermal", pythonize(py, &thermal_result)?)?;
            Ok(dict.into_any().unbind())
        }
        None => Ok(py.None()),
    }
}

// ---------------------------------------------------------------------------
// Microlensing (point source, point lens)
// ---------------------------------------------------------------------------

/// Fit a point-source point-lens model in the BAGLE ``PSPL_Phot_Par_Param1``
/// convention (barycentric t0 and piE).
///
/// Args:
///     bands: Sequence of ``(times_mjd, flux, flux_err, parallax)`` tuples, one per
///         data set. ``parallax`` is None or an (N, 2) sequence of P(t) =
///         (East, North) in AU, as BAGLE's ``parallax_in_direction`` returns.
///     fit_parallax: Fit piE when every band has parallax offsets.
///     parallax_min_delta_chi2: Improvement over a flat light curve the
///         no-parallax fit must reach before piE is fit.
///     parallax_min_gain: Improvement over the no-parallax fit needed to keep
///         piE, times the reduced chi2 when that exceeds 1.
///
/// Returns a dict with ``t0``, ``u0_amp``, ``tE``, ``piE_E``, ``piE_N`` and their
/// ``*_err``, per-band ``source_flux``/``blend_flux``, ``chi2``,
/// ``chi2_no_parallax``, ``chi2_flat`` and ``max_outlier_run``; or None.
#[pyfunction]
#[pyo3(signature = (bands, fit_parallax=true, parallax_min_delta_chi2=25.0, te_min=0.05, te_max=3000.0, u0_max=3.0, pie_max=10.0, min_band_points=3, parallax_min_gain=13.8))]
#[allow(clippy::too_many_arguments)]
fn fit_pspl(
    py: Python<'_>,
    bands: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Option<Vec<[f64; 2]>>)>,
    fit_parallax: bool,
    parallax_min_delta_chi2: f64,
    te_min: f64,
    te_max: f64,
    u0_max: f64,
    pie_max: f64,
    min_band_points: usize,
    parallax_min_gain: f64,
) -> PyResult<PyObject> {
    let opts = PsplFitOptions {
        fit_parallax,
        parallax_min_delta_chi2,
        parallax_min_gain,
        te_min,
        te_max,
        u0_max,
        pie_max,
        min_band_points,
    };
    let bands: Vec<PsplBand> = bands
        .into_iter()
        .map(|(times, flux, flux_err, parallax)| PsplBand { times, flux, flux_err, parallax })
        .collect();
    let result = py.allow_threads(|| rs_fit_pspl(&bands, &opts));
    Ok(pythonize(py, &result)?.unbind())
}

/// PSPL magnification at ``times`` (MJD); pass ``parallax`` (N, 2) to include piE.
#[pyfunction]
#[pyo3(signature = (times, t0, u0_amp, tE, piE_E=0.0, piE_N=0.0, parallax=None))]
#[allow(non_snake_case)]
fn pspl_magnification(
    times: Vec<f64>,
    t0: f64,
    u0_amp: f64,
    tE: f64,
    piE_E: f64,
    piE_N: f64,
    parallax: Option<Vec<[f64; 2]>>,
) -> PyResult<Vec<f64>> {
    if parallax.as_ref().is_some_and(|p| p.len() != times.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "parallax must have one row per time",
        ));
    }
    let params = PsplParams { t0, u0_amp, te: tE, pie_e: piE_E, pie_n: piE_N };
    Ok(rs_pspl_magnification(&times, &params, parallax.as_deref()))
}

/// P(t) = (East, North) in AU for a target at (ra, dec) degrees, from the
/// observer's barycentric ICRS position in AU at each time.
#[pyfunction]
fn parallax_offsets(ra: f64, dec: f64, observer_xyz: Vec<[f64; 3]>) -> Vec<[f64; 2]> {
    rs_parallax_offsets(ra, dec, &observer_xyz)
}

// ---------------------------------------------------------------------------
// Stellar flares
// ---------------------------------------------------------------------------

fn flare_options(
    max_flares: usize,
    exposure_time: Option<f64>,
    baseline_order: usize,
    min_delta_bic: f64,
    t_half_min: Option<f64>,
    t_half_max: Option<f64>,
) -> FlareFitOptions {
    FlareFitOptions { max_flares, exposure_time, baseline_order, min_delta_bic, t_half_min, t_half_max }
}

/// Fit a sum of Davenport et al. (2014) flare templates to one band.
///
/// Flux should be normalised to the quiescent level (F/F_q or F/F_q - 1) so
/// that ``equivalent_duration`` is the usual ED, in the input time unit.
///
/// Args:
///     times, flux, flux_err: Parallel sequences for a single band.
///     max_flares: Largest number of template components tried.
///     exposure_time: Exposure length (same unit as times); the template is
///         averaged over each exposure. None samples it at each timestamp.
///     baseline_order: 0 for a constant baseline, 1 for linear.
///     min_delta_bic: BIC gain required to accept each extra component.
///     t_half_min, t_half_max: Bounds on the FWHM; None picks them from the data.
///
/// Returns a dict with ``flares`` (list of dicts), ``baseline``, ``chi2``,
/// ``reduced_chi2``, ``bic`` and ``per_k_bic``, or None for too few points.
#[pyfunction]
#[pyo3(signature = (times, flux, flux_err, max_flares=4, exposure_time=None, baseline_order=0, min_delta_bic=10.0, t_half_min=None, t_half_max=None))]
#[allow(clippy::too_many_arguments)]
fn fit_flares(
    py: Python<'_>,
    times: Vec<f64>,
    flux: Vec<f64>,
    flux_err: Vec<f64>,
    max_flares: usize,
    exposure_time: Option<f64>,
    baseline_order: usize,
    min_delta_bic: f64,
    t_half_min: Option<f64>,
    t_half_max: Option<f64>,
) -> PyResult<PyObject> {
    let opts = flare_options(max_flares, exposure_time, baseline_order, min_delta_bic, t_half_min, t_half_max);
    let result = py.allow_threads(|| rs_fit_flares(&times, &flux, &flux_err, &opts));
    Ok(pythonize(py, &result)?.unbind())
}

/// Fit many ``(times, flux, flux_err)`` windows in parallel; same options as
/// ``fit_flares``. Returns a list of result dicts (or None).
#[pyfunction]
#[pyo3(signature = (windows, max_flares=4, exposure_time=None, baseline_order=0, min_delta_bic=10.0, t_half_min=None, t_half_max=None))]
#[allow(clippy::too_many_arguments)]
fn fit_flares_batch(
    py: Python<'_>,
    windows: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    max_flares: usize,
    exposure_time: Option<f64>,
    baseline_order: usize,
    min_delta_bic: f64,
    t_half_min: Option<f64>,
    t_half_max: Option<f64>,
) -> PyResult<PyObject> {
    let opts = flare_options(max_flares, exposure_time, baseline_order, min_delta_bic, t_half_min, t_half_max);
    let bands: Vec<BandData> = windows
        .into_iter()
        .map(|(times, values, errors)| BandData { times, values, errors })
        .collect();
    let results = py.allow_threads(|| rs_fit_flares_batch(&bands, &opts));
    Ok(pythonize(py, &results)?.unbind())
}

/// Sum of flare templates (no baseline) at ``times``.
#[pyfunction]
#[pyo3(signature = (times, t_peak, t_half, amplitude, exposure_time=None))]
fn flare_model(
    times: Vec<f64>,
    t_peak: Vec<f64>,
    t_half: Vec<f64>,
    amplitude: Vec<f64>,
    exposure_time: Option<f64>,
) -> PyResult<Vec<f64>> {
    if t_peak.len() != t_half.len() || t_peak.len() != amplitude.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "t_peak, t_half and amplitude must have the same length",
        ));
    }
    let flares: Vec<FlareComponent> = t_peak
        .iter()
        .zip(&t_half)
        .zip(&amplitude)
        .map(|((&t_peak, &t_half), &amplitude)| FlareComponent {
            t_peak,
            t_half,
            amplitude,
            equivalent_duration: f64::NAN,
            t_peak_err: None,
            t_half_err: None,
            amplitude_err: None,
            equivalent_duration_err: None,
        })
        .collect();
    Ok(rs_flare_model(&times, &flares, exposure_time.unwrap_or(0.0)))
}

// ---------------------------------------------------------------------------
// Feature extraction
// ---------------------------------------------------------------------------

/// Extract ~80 features from a single source by running all fitters.
///
/// Args:
///     mag_bands: Magnitude-space band data (for nonparametric, thermal, 2D GP).
///     flux_bands: Flux-space band data (for parametric).
///     ref_band: Reference band for feature extraction (default "r").
///
/// Returns a dict of {feature_name: value_or_None}.
#[pyfunction]
#[pyo3(signature = (mag_bands, flux_bands, ref_band="r"))]
fn extract_features(py: Python<'_>, mag_bands: &PyBandDataMap, flux_bands: &PyBandDataMap, ref_band: &str) -> PyResult<PyObject> {
    let mag = mag_bands.inner.clone();
    let flux = flux_bands.inner.clone();
    let rb = ref_band.to_string();
    let features = py.allow_threads(move || rs_extract_features(&mag, &flux, &rb));
    let dict = PyDict::new(py);
    for (k, v) in &features {
        dict.set_item(k, *v)?;
    }
    Ok(dict.into_any().unbind())
}

/// Extract features for multiple sources in parallel.
///
/// Args:
///     mag_sources: List of magnitude-space BandDataMap objects.
///     flux_sources: List of flux-space BandDataMap objects.
///     ref_band: Reference band (default "r").
///
/// Returns a list of feature dicts.
#[pyfunction]
#[pyo3(signature = (mag_sources, flux_sources, ref_band="r"))]
fn extract_features_batch(py: Python<'_>, mag_sources: Vec<PyBandDataMap>, flux_sources: Vec<PyBandDataMap>, ref_band: &str) -> PyResult<PyObject> {
    let mags: Vec<HashMap<String, BandData>> = mag_sources.into_iter().map(|s| s.inner).collect();
    let fluxes: Vec<HashMap<String, BandData>> = flux_sources.into_iter().map(|s| s.inner).collect();
    let rb = ref_band.to_string();
    let all_features = py.allow_threads(move || rs_extract_features_batch(&mags, &fluxes, &rb));
    let dicts: Vec<_> = all_features.iter().map(|features| {
        let dict = PyDict::new(py);
        for (k, v) in features {
            dict.set_item(k, *v).unwrap();
        }
        dict.into_any()
    }).collect();
    let list = PyList::new(py, &dicts)?;
    Ok(list.into_any().unbind())
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

#[pymodule]
fn lightcurve_fitting(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBandDataMap>()?;
    m.add_function(wrap_pyfunction!(build_mag_bands, m)?)?;
    m.add_function(wrap_pyfunction!(build_flux_bands, m)?)?;
    m.add_function(wrap_pyfunction!(build_raw_flux_bands, m)?)?;
    m.add_function(wrap_pyfunction!(fit_nonparametric, m)?)?;
    m.add_function(wrap_pyfunction!(fit_parametric, m)?)?;
    m.add_function(wrap_pyfunction!(fit_parametric_model, m)?)?;
    m.add_function(wrap_pyfunction!(fit_parametric_multiband, m)?)?;
    m.add_function(wrap_pyfunction!(fit_thermal, m)?)?;
    m.add_function(wrap_pyfunction!(fit_fast, m)?)?;
    m.add_function(wrap_pyfunction!(eval_model, m)?)?;
    m.add_function(wrap_pyfunction!(fit_batch_fast, m)?)?;
    m.add_function(wrap_pyfunction!(fit_batch_nonparametric, m)?)?;
    m.add_function(wrap_pyfunction!(fit_batch_parametric, m)?)?;
    m.add_function(wrap_pyfunction!(fit_gp_predict, m)?)?;
    m.add_function(wrap_pyfunction!(metzger_kn_mags, m)?)?;
    m.add_function(wrap_pyfunction!(fit_kilonova, m)?)?;
    m.add_function(wrap_pyfunction!(fit_kilonova_batch, m)?)?;
    m.add_function(wrap_pyfunction!(kilonova_mags, m)?)?;
    m.add_function(wrap_pyfunction!(kilonova_default_prior, m)?)?;
    m.add_function(wrap_pyfunction!(fit_gp_2d, m)?)?;
    m.add_function(wrap_pyfunction!(extract_features, m)?)?;
    m.add_function(wrap_pyfunction!(extract_features_batch, m)?)?;
    m.add_function(wrap_pyfunction!(fit_flares, m)?)?;
    m.add_function(wrap_pyfunction!(fit_flares_batch, m)?)?;
    m.add_function(wrap_pyfunction!(flare_model, m)?)?;
    m.add_function(wrap_pyfunction!(fit_pspl, m)?)?;
    m.add_function(wrap_pyfunction!(pspl_magnification, m)?)?;
    m.add_function(wrap_pyfunction!(parallax_offsets, m)?)?;
    Ok(())
}
