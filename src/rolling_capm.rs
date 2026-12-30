//! Generic rolling CAPM estimators for panels of asset returns.
//!
//! Panels use rows = observations and columns = assets.

use greeners::GreenersError;
use ndarray::{Array1, Array2};

/// Rolling/single-window CAPM beta and expected-return estimators.
pub struct RollingCAPM;

fn validate_inputs(
    returns: &Array2<f64>,
    market: &Array1<f64>,
    risk_free: &Array1<f64>,
) -> Result<(), GreenersError> {
    if returns.nrows() == 0 || returns.ncols() == 0 {
        return Err(GreenersError::InvalidOperation(
            "rolling CAPM: returns matrix must be non-empty".into(),
        ));
    }
    if market.len() != returns.nrows() || risk_free.len() != returns.nrows() {
        return Err(GreenersError::ShapeMismatch(format!(
            "rolling CAPM: market ({}) and risk_free ({}) must match observations ({})",
            market.len(),
            risk_free.len(),
            returns.nrows()
        )));
    }
    if returns.iter().any(|v| !v.is_finite())
        || market.iter().any(|v| !v.is_finite())
        || risk_free.iter().any(|v| !v.is_finite())
    {
        return Err(GreenersError::InvalidOperation(
            "rolling CAPM: inputs contain non-finite values".into(),
        ));
    }
    Ok(())
}

fn validate_window(n_obs: usize, start: usize, window_len: usize) -> Result<(), GreenersError> {
    if window_len < 2 {
        return Err(GreenersError::InvalidOperation(
            "rolling CAPM: window must have at least 2 observations".into(),
        ));
    }
    if start.checked_add(window_len).is_none_or(|end| end > n_obs) {
        return Err(GreenersError::ShapeMismatch(format!(
            "rolling CAPM: window start={start} len={window_len} exceeds n_obs={n_obs}"
        )));
    }
    Ok(())
}

fn betas_in_window(
    returns: &Array2<f64>,
    market: &Array1<f64>,
    risk_free: &Array1<f64>,
    start: usize,
    window_len: usize,
) -> Array1<f64> {
    let market_excess: Vec<f64> = (0..window_len)
        .map(|k| market[start + k] - risk_free[start + k])
        .collect();
    let market_mean = market_excess.iter().sum::<f64>() / window_len as f64;
    let market_ss: f64 = market_excess
        .iter()
        .map(|value| (value - market_mean).powi(2))
        .sum();
    let k_assets = returns.ncols();
    let mut out = Array1::<f64>::zeros(k_assets);
    if market_ss <= 1e-30 {
        out.fill(f64::NAN);
        return out;
    }
    for j in 0..k_assets {
        let mut asset_mean = 0.0;
        for k in 0..window_len {
            asset_mean += returns[[start + k, j]] - risk_free[start + k];
        }
        asset_mean /= window_len as f64;
        let mut covariance = 0.0;
        for k in 0..window_len {
            let asset_ex = returns[[start + k, j]] - risk_free[start + k];
            covariance += (asset_ex - asset_mean) * (market_excess[k] - market_mean);
        }
        out[j] = covariance / market_ss;
    }
    out
}

impl RollingCAPM {
    /// CAPM betas for every asset in one window.
    pub fn betas(
        returns: &Array2<f64>,
        market: &Array1<f64>,
        risk_free: &Array1<f64>,
        window_start: usize,
        window_len: usize,
    ) -> Result<Array1<f64>, GreenersError> {
        validate_inputs(returns, market, risk_free)?;
        validate_window(returns.nrows(), window_start, window_len)?;
        let betas = betas_in_window(returns, market, risk_free, window_start, window_len);
        if betas.iter().any(|v| !v.is_finite()) {
            return Err(GreenersError::InvalidOperation(
                "rolling CAPM: market excess returns have zero variance".into(),
            ));
        }
        Ok(betas)
    }

    /// CAPM expected returns (`rf + beta * equity_risk_premium`) in one window.
    pub fn expected_returns(
        returns: &Array2<f64>,
        market: &Array1<f64>,
        risk_free: &Array1<f64>,
        window_start: usize,
        window_len: usize,
        risk_free_rate: f64,
        equity_risk_premium: f64,
    ) -> Result<Array1<f64>, GreenersError> {
        if !risk_free_rate.is_finite() || !equity_risk_premium.is_finite() {
            return Err(GreenersError::InvalidOperation(
                "rolling CAPM: risk_free_rate and equity_risk_premium must be finite".into(),
            ));
        }
        let betas = Self::betas(returns, market, risk_free, window_start, window_len)?;
        Ok(betas.mapv(|beta| risk_free_rate + beta * equity_risk_premium))
    }

    /// Rolling CAPM betas for every complete window.
    pub fn rolling_betas(
        returns: &Array2<f64>,
        market: &Array1<f64>,
        risk_free: &Array1<f64>,
        window: usize,
    ) -> Result<Vec<Array1<f64>>, GreenersError> {
        validate_inputs(returns, market, risk_free)?;
        validate_window(returns.nrows(), 0, window)?;
        let mut out = Vec::with_capacity(returns.nrows() - window + 1);
        for start in 0..=returns.nrows() - window {
            out.push(Self::betas(returns, market, risk_free, start, window)?);
        }
        Ok(out)
    }

    /// Rolling CAPM expected returns for every complete window.
    ///
    /// `risk_free_rates` must have one entry per complete window (one per
    /// start index) and `equity_risk_premium` is applied to every window.
    pub fn rolling_expected_returns(
        returns: &Array2<f64>,
        market: &Array1<f64>,
        risk_free: &Array1<f64>,
        window: usize,
        risk_free_rates: &Array1<f64>,
        equity_risk_premium: f64,
    ) -> Result<Vec<Array1<f64>>, GreenersError> {
        validate_inputs(returns, market, risk_free)?;
        validate_window(returns.nrows(), 0, window)?;
        let n_windows = returns.nrows() - window + 1;
        if risk_free_rates.len() != n_windows {
            return Err(GreenersError::ShapeMismatch(format!(
                "rolling CAPM: risk_free_rates has {} entries but expected {n_windows} windows",
                risk_free_rates.len()
            )));
        }
        let mut out = Vec::with_capacity(n_windows);
        for start in 0..n_windows {
            out.push(Self::expected_returns(
                returns,
                market,
                risk_free,
                start,
                window,
                risk_free_rates[start],
                equity_risk_premium,
            )?);
        }
        Ok(out)
    }
}
