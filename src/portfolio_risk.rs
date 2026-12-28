//! Portfolio risk metrics from a portfolio return series and covariance-based
//! risk contributions.
//!
//! `PortfolioRisk::from_returns` computes annualized return, volatility,
//! Sharpe ratio, historical Value-at-Risk (VaR), Conditional VaR (CVaR) and
//! maximum drawdown from a series of periodic portfolio returns.
//! `PortfolioRisk::risk_contributions` decomposes portfolio variance into
//! per-asset contributions using the covariance matrix.

use greeners::GreenersError;
use ndarray::{Array1, Array2};
use std::fmt;

/// Risk metrics for a single portfolio return series.
#[derive(Debug, Clone)]
pub struct PortfolioRiskResult {
    /// Number of return observations.
    pub n_obs: usize,
    /// Periods per year used for annualization (e.g. `252.0` daily).
    pub periods_per_year: f64,
    /// Risk-free rate per year (same units as annualized return).
    pub risk_free_rate: f64,
    /// Confidence level for VaR/CVaR (e.g. `0.95`).
    pub confidence_level: f64,
    /// Arithmetic mean return per period.
    pub mean_return: f64,
    /// Annualized arithmetic mean return.
    pub annualized_return: f64,
    /// Annualized sample variance.
    pub variance: f64,
    /// Annualized sample standard deviation.
    pub volatility: f64,
    /// Annualized Sharpe ratio: `(annualized_return - risk_free_rate) / volatility`.
    pub sharpe_ratio: f64,
    /// Historical VaR at `confidence_level`, as a positive loss fraction.
    pub var: f64,
    /// Historical CVaR/Expected Shortfall at `confidence_level`, as a positive
    /// loss fraction (average loss conditional on being at or below VaR).
    pub cvar: f64,
    /// Maximum drawdown of compounded wealth (`exp(cumulative return)`), as a
    /// positive fraction.
    pub max_drawdown: f64,
}

impl PortfolioRiskResult {
    /// Exports the risk metrics as CSV text.
    pub fn to_csv_string(&self) -> String {
        let mut csv = String::new();
        csv.push_str("metric,value\n");
        csv.push_str(&format!("n_obs,{}\n", self.n_obs));
        csv.push_str(&format!("mean_return,{:.8}\n", self.mean_return));
        csv.push_str(&format!(
            "annualized_return,{:.8}\n",
            self.annualized_return
        ));
        csv.push_str(&format!("variance,{:.8}\n", self.variance));
        csv.push_str(&format!("volatility,{:.8}\n", self.volatility));
        csv.push_str(&format!("sharpe_ratio,{:.8}\n", self.sharpe_ratio));
        csv.push_str(&format!("var,{:.8}\n", self.var));
        csv.push_str(&format!("cvar,{:.8}\n", self.cvar));
        csv.push_str(&format!("max_drawdown,{:.8}\n", self.max_drawdown));
        csv.push_str(&format!("confidence_level,{:.8}\n", self.confidence_level));
        csv
    }
}

impl fmt::Display for PortfolioRiskResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "\n{}", "=".repeat(80))?;
        writeln!(f, "PORTFOLIO RISK METRICS")?;
        writeln!(f, "{}", "=".repeat(80))?;
        writeln!(f, "Observations: {}", self.n_obs)?;
        writeln!(f, "Periods per year: {:.2}", self.periods_per_year)?;
        writeln!(f, "Risk-free rate: {:.4}%", self.risk_free_rate * 100.0)?;
        writeln!(f, "Confidence level: {:.2}%", self.confidence_level * 100.0)?;
        writeln!(f, "\n{}", "-".repeat(80))?;
        writeln!(f, "RETURN AND VOLATILITY")?;
        writeln!(f, "{}", "-".repeat(80))?;
        writeln!(
            f,
            "Annualized return:  {:>12.6} ({:>7.2}%)",
            self.annualized_return,
            self.annualized_return * 100.0
        )?;
        writeln!(
            f,
            "Annualized volatility: {:>10.6} ({:>7.2}%)",
            self.volatility,
            self.volatility * 100.0
        )?;
        writeln!(f, "Variance:           {:>12.8}", self.variance)?;
        writeln!(f, "Sharpe ratio:       {:>12.4}", self.sharpe_ratio)?;
        writeln!(f, "\n{}", "-".repeat(80))?;
        writeln!(f, "TAIL RISK AND DRAWDOWN")?;
        writeln!(f, "{}", "-".repeat(80))?;
        writeln!(
            f,
            "Historical VaR:     {:>12.6} ({:>7.2}%)",
            self.var,
            self.var * 100.0
        )?;
        writeln!(
            f,
            "Historical CVaR:    {:>12.6} ({:>7.2}%)",
            self.cvar,
            self.cvar * 100.0
        )?;
        writeln!(
            f,
            "Maximum drawdown:   {:>12.6} ({:>7.2}%)",
            self.max_drawdown,
            self.max_drawdown * 100.0
        )?;
        writeln!(f, "{}", "=".repeat(80))?;
        Ok(())
    }
}

/// Portfolio risk analysis utilities.
pub struct PortfolioRisk;

impl PortfolioRisk {
    /// Computes risk metrics from a periodic portfolio return series.
    ///
    /// `var` and `cvar` are returned as positive loss fractions. VaR uses the
    /// historical quantile with linear interpolation at `1 - confidence_level`;
    /// CVaR is the average of returns at or below that quantile. Max drawdown
    /// compounds returns as `wealth *= exp(r)`.
    ///
    /// # Example
    /// ```
    /// use frenchrs::PortfolioRisk;
    /// use ndarray::array;
    ///
    /// let returns = array![0.01, -0.02, 0.03, -0.01, 0.0];
    /// let risk = PortfolioRisk::from_returns(&returns, 0.02, 252.0, 0.95).unwrap();
    /// assert_eq!(risk.n_obs, 5);
    /// assert!(risk.volatility > 0.0);
    /// assert!(risk.var > 0.0);
    /// ```
    pub fn from_returns(
        portfolio_returns: &Array1<f64>,
        risk_free_rate: f64,
        periods_per_year: f64,
        confidence_level: f64,
    ) -> Result<PortfolioRiskResult, GreenersError> {
        let n_obs = portfolio_returns.len();
        if n_obs < 2 {
            return Err(GreenersError::InvalidOperation(format!(
                "Need at least 2 observations for portfolio risk metrics, got {n_obs}"
            )));
        }
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return Err(GreenersError::InvalidOperation(
                "periods_per_year must be a finite positive number".to_string(),
            ));
        }
        if !risk_free_rate.is_finite() {
            return Err(GreenersError::InvalidOperation(
                "risk_free_rate must be finite".to_string(),
            ));
        }
        if !confidence_level.is_finite() || !(0.0 < confidence_level && confidence_level < 1.0) {
            return Err(GreenersError::InvalidOperation(
                "confidence_level must be in (0, 1)".to_string(),
            ));
        }
        for &r in portfolio_returns.iter() {
            if !r.is_finite() {
                return Err(GreenersError::InvalidOperation(
                    "portfolio returns contain non-finite values".to_string(),
                ));
            }
        }

        let mean_return = portfolio_returns.sum() / n_obs as f64;
        let mut sum_sq = 0.0;
        for &r in portfolio_returns.iter() {
            sum_sq += (r - mean_return).powi(2);
        }
        let variance = (sum_sq / (n_obs - 1) as f64) * periods_per_year;
        let volatility = variance.max(0.0).sqrt();
        let annualized_return = mean_return * periods_per_year;
        let sharpe_ratio = if volatility > 1e-15 {
            (annualized_return - risk_free_rate) / volatility
        } else {
            0.0
        };

        let mut sorted = portfolio_returns.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q = quantile_sorted(&sorted, 1.0 - confidence_level);
        let var = -q;
        let mut tail_sum = 0.0;
        let mut tail_count = 0usize;
        for &r in &sorted {
            if r <= q {
                tail_sum += r;
                tail_count += 1;
            }
        }
        let cvar = if tail_count > 0 {
            -(tail_sum / tail_count as f64)
        } else {
            -q
        };

        let mut wealth = 1.0_f64;
        let mut peak = 1.0_f64;
        let mut max_drawdown = 0.0_f64;
        for &r in portfolio_returns.iter() {
            wealth *= r.exp();
            if wealth > peak {
                peak = wealth;
            }
            if peak > 0.0 {
                let drawdown = (peak - wealth) / peak;
                if drawdown > max_drawdown {
                    max_drawdown = drawdown;
                }
            }
        }

        Ok(PortfolioRiskResult {
            n_obs,
            periods_per_year,
            risk_free_rate,
            confidence_level,
            mean_return,
            annualized_return,
            variance,
            volatility,
            sharpe_ratio,
            var,
            cvar,
            max_drawdown,
        })
    }

    /// Decomposes portfolio variance into per-asset risk contributions.
    ///
    /// Returns `c_i = w_i * (Σ w)_i / (w' Σ w)`; contributions sum to one when
    /// portfolio variance is positive. A zero-variance portfolio returns zeros.
    pub fn risk_contributions(
        weights: &Array1<f64>,
        cov: &Array2<f64>,
    ) -> Result<Array1<f64>, GreenersError> {
        let n_assets = crate::markowitz::validate_square_covariance(cov)?;
        if weights.len() != n_assets {
            return Err(GreenersError::ShapeMismatch(format!(
                "Weights has {} elements but covariance is {}x{}",
                weights.len(),
                n_assets,
                n_assets
            )));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(GreenersError::InvalidOperation(
                "Weights contain non-finite values".to_string(),
            ));
        }
        let mut out = Array1::zeros(n_assets);
        let cw = cov.dot(weights);
        let variance: f64 = weights.dot(&cw);
        if variance > 1e-18 {
            for i in 0..n_assets {
                out[i] = weights[i] * cw[i] / variance;
            }
        }
        Ok(out)
    }
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let w = idx - lo as f64;
        sorted[lo] * (1.0 - w) + sorted[hi] * w
    }
}
