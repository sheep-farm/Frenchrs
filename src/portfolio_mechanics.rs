//! Generic portfolio mechanics independent of any optimization strategy.
//!
//! These primitives cover weight drift over a return period, turnover and
//! transaction costs. They are intentionally strategy-agnostic.

use greeners::GreenersError;
use ndarray::Array1;

/// Result of drifting portfolio weights over one period.
#[derive(Debug, Clone)]
pub struct PortfolioStep {
    /// Portfolio log return for the period.
    pub log_return: f64,
    /// Weights after drift (before any rebalance).
    pub weights: Array1<f64>,
}

/// Generic weight drift, turnover and transaction-cost primitives.
pub struct PortfolioMechanics;

fn validate_weights(weights: &Array1<f64>, name: &str) -> Result<(), GreenersError> {
    if weights.is_empty() {
        return Err(GreenersError::InvalidOperation(format!(
            "portfolio mechanics: {name} weights are empty"
        )));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(GreenersError::InvalidOperation(format!(
            "portfolio mechanics: {name} weights contain non-finite values"
        )));
    }
    Ok(())
}

impl PortfolioMechanics {
    /// Half-L1 turnover between two weight vectors.
    pub fn turnover(previous: &Array1<f64>, target: &Array1<f64>) -> Result<f64, GreenersError> {
        if previous.len() != target.len() {
            return Err(GreenersError::ShapeMismatch(format!(
                "portfolio mechanics: weight lengths differ ({} vs {})",
                previous.len(),
                target.len()
            )));
        }
        validate_weights(previous, "previous")?;
        validate_weights(target, "target")?;
        let sum = previous
            .iter()
            .zip(target.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
        Ok(0.5 * sum)
    }

    /// One-way transaction cost from turnover in basis points.
    pub fn transaction_cost(turnover: f64, cost_bps: f64) -> Result<f64, GreenersError> {
        if !turnover.is_finite() || turnover < 0.0 {
            return Err(GreenersError::InvalidOperation(
                "portfolio mechanics: turnover must be finite and non-negative".into(),
            ));
        }
        if !cost_bps.is_finite() || cost_bps < 0.0 {
            return Err(GreenersError::InvalidOperation(
                "portfolio mechanics: cost_bps must be finite and non-negative".into(),
            ));
        }
        Ok(turnover * cost_bps / 10_000.0)
    }

    /// Drift weights over one period using log returns per asset.
    ///
    /// Computes gross growth `sum_i w_i exp(r_i)`, portfolio log return
    /// `ln(gross)` and post-drift weights `w_i exp(r_i) / gross`.
    pub fn drift_log_returns(
        weights: &Array1<f64>,
        log_returns: &Array1<f64>,
    ) -> Result<PortfolioStep, GreenersError> {
        validate_weights(weights, "weights")?;
        if weights.len() != log_returns.len() {
            return Err(GreenersError::ShapeMismatch(format!(
                "portfolio mechanics: weights ({}) and returns ({}) lengths differ",
                weights.len(),
                log_returns.len()
            )));
        }
        if log_returns.iter().any(|v| !v.is_finite()) {
            return Err(GreenersError::InvalidOperation(
                "portfolio mechanics: returns contain non-finite values".into(),
            ));
        }
        let growth: Vec<f64> = log_returns.iter().map(|r| r.exp()).collect();
        let gross: f64 = weights.iter().zip(growth.iter()).map(|(w, g)| w * g).sum();
        if !gross.is_finite() || gross <= 0.0 {
            return Err(GreenersError::InvalidOperation(
                "portfolio mechanics: gross portfolio growth must be positive".into(),
            ));
        }
        let drifted = Array1::from_iter(
            weights
                .iter()
                .zip(growth.iter())
                .map(|(w, g)| w * g / gross),
        );
        Ok(PortfolioStep {
            log_return: gross.ln(),
            weights: drifted,
        })
    }

    /// Drift weights over one period using simple returns per asset.
    pub fn drift_simple_returns(
        weights: &Array1<f64>,
        simple_returns: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>), GreenersError> {
        validate_weights(weights, "weights")?;
        if weights.len() != simple_returns.len() {
            return Err(GreenersError::ShapeMismatch(format!(
                "portfolio mechanics: weights ({}) and returns ({}) lengths differ",
                weights.len(),
                simple_returns.len()
            )));
        }
        if simple_returns.iter().any(|v| !v.is_finite()) {
            return Err(GreenersError::InvalidOperation(
                "portfolio mechanics: returns contain non-finite values".into(),
            ));
        }
        let gross: f64 = weights
            .iter()
            .zip(simple_returns.iter())
            .map(|(w, r)| w * (1.0 + r))
            .sum();
        if !gross.is_finite() || gross <= 0.0 {
            return Err(GreenersError::InvalidOperation(
                "portfolio mechanics: gross portfolio growth must be positive".into(),
            ));
        }
        let drifted = Array1::from_iter(
            weights
                .iter()
                .zip(simple_returns.iter())
                .map(|(w, r)| w * (1.0 + r) / gross),
        );
        Ok((gross - 1.0, drifted))
    }
}
