//! Markowitz mean-variance portfolio optimization.
//!
//! This module provides long-only (and box-constrained) mean-variance
//! optimization:
//!
//! - Global minimum-variance portfolio
//! - Maximum Sharpe ratio (tangency) portfolio
//! - Minimum-variance portfolio for a target expected return
//! - Efficient frontier
//!
//! All solvers use a primal active-set method for strictly convex quadratic
//! programs with equality and box constraints. Inputs are expected returns per
//! period and a covariance matrix in the same units; use
//! [`Markowitz::sample_mean_covariance`] to estimate annualized moments from a
//! matrix of returns (rows = observations, columns = assets).

use greeners::GreenersError;
use ndarray::{Array1, Array2};
use std::cmp::Ordering;
use std::fmt;

const RIDGE: f64 = 1e-12;
const CONSTRAINT_TOL: f64 = 1e-10;
const MAX_ITER: usize = 2000;

/// Box and budget constraints for portfolio weights.
///
/// The feasible set is `lower_bounds <= w <= upper_bounds` and
/// `sum(w) = budget`. The default is a fully invested, long-only portfolio:
/// `lower = 0`, `upper = 1`, `budget = 1`.
#[derive(Debug, Clone)]
pub struct PortfolioConstraints {
    /// Lower bound for each asset weight (inclusive).
    pub lower_bounds: Array1<f64>,
    /// Upper bound for each asset weight (inclusive).
    pub upper_bounds: Array1<f64>,
    /// Sum of weights (budget), typically `1.0`.
    pub budget: f64,
}

impl PortfolioConstraints {
    /// Fully invested, long-only constraints: `0 <= w_i <= 1`, `sum(w) = 1`.
    pub fn long_only(n_assets: usize) -> Self {
        Self {
            lower_bounds: Array1::zeros(n_assets),
            upper_bounds: Array1::ones(n_assets),
            budget: 1.0,
        }
    }

    /// Long-only constraints with a per-asset upper bound (`0 <= w_i <= upper_i`).
    pub fn with_upper_bounds(upper_bounds: Array1<f64>) -> Result<Self, GreenersError> {
        let n_assets = upper_bounds.len();
        Self::with_bounds(Array1::zeros(n_assets), upper_bounds, 1.0)
    }

    /// Long-only constraints with the same maximum weight for every asset.
    pub fn with_caps(n_assets: usize, max_weight: f64) -> Result<Self, GreenersError> {
        if n_assets == 0 {
            return Err(GreenersError::InvalidOperation(
                "Number of assets must be positive".to_string(),
            ));
        }
        if !max_weight.is_finite() || max_weight <= 0.0 {
            return Err(GreenersError::InvalidOperation(
                "max_weight must be a finite positive number".to_string(),
            ));
        }
        Self::with_upper_bounds(Array1::from_elem(n_assets, max_weight))
    }

    /// General box constraints plus a budget equality.
    pub fn with_bounds(
        lower_bounds: Array1<f64>,
        upper_bounds: Array1<f64>,
        budget: f64,
    ) -> Result<Self, GreenersError> {
        let n_assets = lower_bounds.len();
        if upper_bounds.len() != n_assets {
            return Err(GreenersError::ShapeMismatch(format!(
                "lower_bounds has {} elements but upper_bounds has {}",
                n_assets,
                upper_bounds.len()
            )));
        }
        if n_assets == 0 {
            return Err(GreenersError::InvalidOperation(
                "Number of assets must be positive".to_string(),
            ));
        }
        if !budget.is_finite() {
            return Err(GreenersError::InvalidOperation(
                "budget must be finite".to_string(),
            ));
        }
        for i in 0..n_assets {
            if !lower_bounds[i].is_finite() || !upper_bounds[i].is_finite() {
                return Err(GreenersError::InvalidOperation(
                    "Bounds must be finite".to_string(),
                ));
            }
            if lower_bounds[i] > upper_bounds[i] {
                return Err(GreenersError::InvalidOperation(format!(
                    "lower bound exceeds upper bound for asset {}: {} > {}",
                    i + 1,
                    lower_bounds[i],
                    upper_bounds[i]
                )));
            }
        }
        let constraints = Self {
            lower_bounds,
            upper_bounds,
            budget,
        };
        constraints.validate(n_assets)?;
        Ok(constraints)
    }

    /// Checks that the constraints are well-formed for `n_assets`.
    pub fn validate(&self, n_assets: usize) -> Result<(), GreenersError> {
        if self.lower_bounds.len() != n_assets || self.upper_bounds.len() != n_assets {
            return Err(GreenersError::ShapeMismatch(format!(
                "Expected constraints for {} assets, got lower={} upper={}",
                n_assets,
                self.lower_bounds.len(),
                self.upper_bounds.len()
            )));
        }
        if !self.budget.is_finite() {
            return Err(GreenersError::InvalidOperation(
                "budget must be finite".to_string(),
            ));
        }
        let mut min_sum = 0.0;
        let mut max_sum = 0.0;
        for i in 0..n_assets {
            let lo = self.lower_bounds[i];
            let hi = self.upper_bounds[i];
            if !lo.is_finite() || !hi.is_finite() {
                return Err(GreenersError::InvalidOperation(
                    "Bounds must be finite".to_string(),
                ));
            }
            if lo > hi {
                return Err(GreenersError::InvalidOperation(format!(
                    "lower bound exceeds upper bound for asset {}: {} > {}",
                    i + 1,
                    lo,
                    hi
                )));
            }
            min_sum += lo;
            max_sum += hi;
        }
        let tol = CONSTRAINT_TOL * (1.0 + self.budget.abs());
        if min_sum > self.budget + tol {
            return Err(GreenersError::InvalidOperation(format!(
                "Infeasible constraints: sum of lower bounds ({min_sum}) exceeds budget ({})",
                self.budget
            )));
        }
        if max_sum < self.budget - tol {
            return Err(GreenersError::InvalidOperation(format!(
                "Infeasible constraints: sum of upper bounds ({max_sum}) is below budget ({})",
                self.budget
            )));
        }
        Ok(())
    }

    /// Returns true when `weights` satisfies the bounds and budget within `tol`.
    pub fn is_feasible(&self, weights: &Array1<f64>, tol: f64) -> bool {
        let n = weights.len();
        if self.lower_bounds.len() != n || self.upper_bounds.len() != n {
            return false;
        }
        let mut sum = 0.0;
        for i in 0..n {
            let w = weights[i];
            if !w.is_finite() || w < self.lower_bounds[i] - tol || w > self.upper_bounds[i] + tol {
                return false;
            }
            sum += w;
        }
        (sum - self.budget).abs() <= tol * (1.0 + self.budget.abs())
    }
}

/// Result of a Markowitz mean-variance optimization.
#[derive(Debug, Clone)]
pub struct MarkowitzResult {
    /// Optimal portfolio weights.
    pub weights: Array1<f64>,
    /// Expected return of the portfolio (`None` for min-variance without returns).
    pub expected_return: Option<f64>,
    /// Portfolio variance (`w' Σ w`).
    pub variance: f64,
    /// Portfolio volatility (`sqrt(variance)`).
    pub volatility: f64,
    /// Sharpe ratio if expected returns and a risk-free rate were supplied.
    pub sharpe_ratio: Option<f64>,
    /// Target expected return when the optimization targeted one.
    pub target_return: Option<f64>,
    /// Number of assets.
    pub n_assets: usize,
    /// Number of active-set iterations used by the solver.
    pub iterations: usize,
    /// Whether the solver converged.
    pub converged: bool,
}

impl MarkowitzResult {
    /// Sum of the portfolio weights.
    pub fn weights_sum(&self) -> f64 {
        self.weights.sum()
    }

    /// True if all weights are non-negative within `tol`.
    pub fn is_long_only(&self, tol: f64) -> bool {
        self.weights.iter().all(|&w| w >= -tol)
    }

    /// True if weights sum to one within `tol`.
    pub fn is_fully_invested(&self, tol: f64) -> bool {
        (self.weights_sum() - 1.0).abs() <= tol
    }

    /// True if the weights satisfy the given constraints within `tol`.
    pub fn is_feasible(&self, constraints: &PortfolioConstraints, tol: f64) -> bool {
        constraints.is_feasible(&self.weights, tol)
    }

    /// Exports the result (summary metrics and weights) as CSV text.
    pub fn to_csv_string(&self) -> String {
        let mut csv = String::new();
        csv.push_str("metric,value\n");
        if let Some(ret) = self.expected_return {
            csv.push_str(&format!("expected_return,{ret:.8}\n"));
        }
        csv.push_str(&format!("variance,{:.8}\n", self.variance));
        csv.push_str(&format!("volatility,{:.8}\n", self.volatility));
        if let Some(sharpe) = self.sharpe_ratio {
            csv.push_str(&format!("sharpe_ratio,{sharpe:.8}\n"));
        }
        if let Some(target) = self.target_return {
            csv.push_str(&format!("target_return,{target:.8}\n"));
        }
        csv.push_str("asset,weight\n");
        for (i, &w) in self.weights.iter().enumerate() {
            csv.push_str(&format!("Asset{},{:.8}\n", i + 1, w));
        }
        csv
    }
}

impl fmt::Display for MarkowitzResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "\n{}", "=".repeat(80))?;
        writeln!(f, "MARKOWITZ MEAN-VARIANCE OPTIMIZATION - RESULTS")?;
        writeln!(f, "{}", "=".repeat(80))?;
        writeln!(f, "Assets: {}", self.n_assets)?;
        if let Some(target) = self.target_return {
            writeln!(f, "Target Return: {:.6}", target)?;
        }
        if let Some(ret) = self.expected_return {
            writeln!(f, "Expected Return: {:.6} ({:.2}%)", ret, ret * 100.0)?;
        }
        writeln!(
            f,
            "Volatility: {:.6} ({:.2}%)",
            self.volatility,
            self.volatility * 100.0
        )?;
        writeln!(f, "Variance: {:.8}", self.variance)?;
        if let Some(sharpe) = self.sharpe_ratio {
            writeln!(f, "Sharpe Ratio: {:.4}", sharpe)?;
        }
        writeln!(f, "Iterations: {}", self.iterations)?;
        writeln!(
            f,
            "Converged: {}",
            if self.converged { "yes" } else { "no" }
        )?;
        writeln!(f, "\n{}", "-".repeat(80))?;
        writeln!(f, "WEIGHTS")?;
        writeln!(f, "{}", "-".repeat(80))?;
        for (i, &w) in self.weights.iter().enumerate() {
            writeln!(f, "Asset {:<6} {:>12.6} ({:>6.2}%)", i + 1, w, w * 100.0)?;
        }
        writeln!(f, "{}", "=".repeat(80))?;
        Ok(())
    }
}

/// Result of heuristic cardinality pruning by tracking error.
#[derive(Debug, Clone)]
pub struct CardinalityPruningResult {
    /// Pruned and renormalized weights.
    pub weights: Array1<f64>,
    /// Number of assets with positive weight.
    pub n_positions: usize,
    /// Annualized tracking error versus the input weights (in the same units
    /// as the volatility of the covariance matrix).
    pub tracking_error: f64,
    /// Weight cutoff used for the selected candidate.
    pub threshold: f64,
    /// Maximum number of positions requested.
    pub max_positions: usize,
    /// Tracking-error target requested.
    pub tracking_error_target: f64,
    /// True when the selected candidate satisfies the tracking-error target.
    pub meets_target: bool,
    /// True when no threshold candidate met the target and the best fallback
    /// (or a top-k fallback) was used.
    pub used_fallback: bool,
    /// Number of assets in the input portfolio.
    pub n_assets: usize,
}

impl CardinalityPruningResult {
    /// Exports the pruning summary and weights as CSV text.
    pub fn to_csv_string(&self) -> String {
        let mut csv = String::new();
        csv.push_str("metric,value\n");
        csv.push_str(&format!("n_assets,{}\n", self.n_assets));
        csv.push_str(&format!("n_positions,{}\n", self.n_positions));
        csv.push_str(&format!("max_positions,{}\n", self.max_positions));
        csv.push_str(&format!(
            "tracking_error_target,{:.8}\n",
            self.tracking_error_target
        ));
        csv.push_str(&format!("tracking_error,{:.8}\n", self.tracking_error));
        csv.push_str(&format!("threshold,{:.8}\n", self.threshold));
        csv.push_str(&format!("meets_target,{}\n", self.meets_target));
        csv.push_str(&format!("used_fallback,{}\n", self.used_fallback));
        csv.push_str("asset,weight\n");
        for (i, &w) in self.weights.iter().enumerate() {
            csv.push_str(&format!("Asset{},{:.8}\n", i + 1, w));
        }
        csv
    }
}

impl fmt::Display for CardinalityPruningResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "\n{}", "=".repeat(80))?;
        writeln!(f, "CARDINALITY PRUNING BY TRACKING ERROR (HEURISTIC)")?;
        writeln!(f, "{}", "=".repeat(80))?;
        writeln!(f, "Assets: {}", self.n_assets)?;
        writeln!(f, "Selected positions: {}", self.n_positions)?;
        writeln!(f, "Max positions: {}", self.max_positions)?;
        writeln!(
            f,
            "Tracking error: {:.6} (target {:.6}, meets target: {})",
            self.tracking_error, self.tracking_error_target, self.meets_target
        )?;
        writeln!(f, "Weight threshold: {:.6}", self.threshold)?;
        writeln!(f, "Used fallback: {}", self.used_fallback)?;
        writeln!(f, "{}", "=".repeat(80))?;
        Ok(())
    }
}

/// Markowitz mean-variance portfolio optimization.
pub struct Markowitz;

impl Markowitz {
    /// Estimates sample expected returns and covariance from a returns matrix.
    ///
    /// `returns` has shape `n_obs x n_assets`. Both the mean vector and the
    /// sample covariance (denominator `n_obs - 1`) are multiplied by
    /// `annualization` (for example `252.0` for daily returns or `12.0` for
    /// monthly returns).
    pub fn sample_mean_covariance(
        returns: &Array2<f64>,
        annualization: f64,
    ) -> Result<(Array1<f64>, Array2<f64>), GreenersError> {
        let (n_obs, n_assets) = returns.dim();
        if n_obs < 2 {
            return Err(GreenersError::InvalidOperation(format!(
                "Need at least 2 observations to estimate moments, got {n_obs}"
            )));
        }
        if n_assets == 0 {
            return Err(GreenersError::InvalidOperation(
                "Number of assets must be positive".to_string(),
            ));
        }
        if !annualization.is_finite() || annualization <= 0.0 {
            return Err(GreenersError::InvalidOperation(
                "annualization must be a finite positive number".to_string(),
            ));
        }
        for &v in returns.iter() {
            if !v.is_finite() {
                return Err(GreenersError::InvalidOperation(
                    "returns contains non-finite values".to_string(),
                ));
            }
        }

        let mut means = Array1::zeros(n_assets);
        for j in 0..n_assets {
            let mut sum = 0.0;
            for i in 0..n_obs {
                sum += returns[[i, j]];
            }
            means[j] = sum / n_obs as f64;
        }

        let mut cov = Array2::zeros((n_assets, n_assets));
        let denom = (n_obs - 1) as f64;
        for i in 0..n_assets {
            for j in i..n_assets {
                let mut s = 0.0;
                for t in 0..n_obs {
                    s += (returns[[t, i]] - means[i]) * (returns[[t, j]] - means[j]);
                }
                let value = (s / denom) * annualization;
                cov[[i, j]] = value;
                cov[[j, i]] = value;
            }
        }
        Ok((means * annualization, cov))
    }

    /// Global minimum-variance portfolio under long-only, fully invested constraints.
    ///
    /// # Example
    /// ```
    /// use frenchrs::Markowitz;
    /// use ndarray::array;
    ///
    /// let cov = array![[1.0, 0.0], [0.0, 4.0]];
    /// let result = Markowitz::min_variance(&cov).unwrap();
    /// assert!((result.weights[0] - 0.8).abs() < 1e-8);
    /// assert!((result.weights[1] - 0.2).abs() < 1e-8);
    /// ```
    pub fn min_variance(cov: &Array2<f64>) -> Result<MarkowitzResult, GreenersError> {
        let constraints = PortfolioConstraints::long_only(cov.nrows());
        Self::min_variance_with_constraints(cov, &constraints)
    }

    /// Global minimum-variance portfolio under explicit box and budget constraints.
    pub fn min_variance_with_constraints(
        cov: &Array2<f64>,
        constraints: &PortfolioConstraints,
    ) -> Result<MarkowitzResult, GreenersError> {
        let n_assets = validate_square_covariance(cov)?;
        constraints.validate(n_assets)?;
        let (q, _scale) = prepare_covariance(cov)?;

        let a = Array2::from_elem((1, n_assets), 1.0);
        let b = Array1::from_elem(1, constraints.budget);
        let linear = Array1::zeros(n_assets);
        let x0 = project_box_budget(
            &Array1::from_elem(n_assets, constraints.budget / n_assets as f64),
            &constraints.lower_bounds,
            &constraints.upper_bounds,
            constraints.budget,
        )?;
        let solution = solve_box_qp(
            &q,
            &linear,
            &a,
            &b,
            &constraints.lower_bounds,
            &constraints.upper_bounds,
            &x0,
            MAX_ITER,
        )?;
        Ok(build_result(
            solution.weights,
            None,
            None,
            None,
            cov,
            n_assets,
            solution.iterations,
        ))
    }

    /// Maximum Sharpe ratio (tangency) portfolio under long-only constraints.
    ///
    /// `risk_free_rate` is expressed per period in the same units as
    /// `expected_returns`.
    pub fn max_sharpe(
        expected_returns: &Array1<f64>,
        cov: &Array2<f64>,
        risk_free_rate: f64,
    ) -> Result<MarkowitzResult, GreenersError> {
        let constraints = PortfolioConstraints::long_only(expected_returns.len());
        Self::max_sharpe_with_constraints(expected_returns, cov, risk_free_rate, &constraints)
    }

    /// Maximum Sharpe ratio portfolio under explicit box and budget constraints.
    pub fn max_sharpe_with_constraints(
        expected_returns: &Array1<f64>,
        cov: &Array2<f64>,
        risk_free_rate: f64,
        constraints: &PortfolioConstraints,
    ) -> Result<MarkowitzResult, GreenersError> {
        let n_assets = validate_square_covariance(cov)?;
        validate_expected_returns(expected_returns, n_assets)?;
        validate_risk_free_rate(risk_free_rate)?;
        constraints.validate(n_assets)?;

        let min_var = Self::min_variance_with_constraints(cov, constraints)?;
        let r_min_var = expected_returns.dot(&min_var.weights);
        let (_w_min_ret, r_min_ret) = extreme_return_weights(expected_returns, constraints, false)?;
        let (w_max_ret, r_max_ret) = extreme_return_weights(expected_returns, constraints, true)?;

        if r_min_ret > r_max_ret + CONSTRAINT_TOL {
            return Err(GreenersError::OptimizationFailed);
        }
        let upper = r_max_ret.max(r_min_var);
        let range = upper - r_min_var;
        if range <= CONSTRAINT_TOL * (1.0 + r_min_var.abs().max(upper.abs())) {
            return Ok(build_result(
                min_var.weights,
                Some(expected_returns),
                Some(risk_free_rate),
                None,
                cov,
                n_assets,
                min_var.iterations,
            ));
        }

        let extract = |weights: &Array1<f64>| -> (f64, f64, f64) {
            let er = expected_returns.dot(weights);
            let variance = portfolio_variance(weights, cov);
            let volatility = variance.max(0.0).sqrt();
            let sharpe = sharpe_value(er, risk_free_rate, volatility);
            (er, variance, sharpe)
        };

        let mut best_weights = min_var.weights.clone();
        let mut best_sharpe = extract(&min_var.weights).2;
        let mut best_iterations = min_var.iterations;

        let max_ret_stats = extract(&w_max_ret);
        if max_ret_stats.2 > best_sharpe {
            best_weights = w_max_ret.clone();
            best_sharpe = max_ret_stats.2;
            best_iterations = 0;
        }

        // Coarse grid followed by golden-section refinement. This keeps the
        // search robust when box constraints introduce kinks in the frontier.
        let grid_steps = 8usize;
        let mut grid_results: Vec<(f64, f64, Array1<f64>, usize)> = Vec::new();
        let mut best_grid = 0usize;
        for step in 0..=grid_steps {
            let frac = step as f64 / grid_steps as f64;
            let target = r_min_var + frac * range;
            let (weights, iterations) = if step == 0 {
                (min_var.weights.clone(), min_var.iterations)
            } else if step == grid_steps {
                (w_max_ret.clone(), 0)
            } else {
                let res = Self::target_return_with_constraints(
                    expected_returns,
                    cov,
                    target,
                    risk_free_rate,
                    constraints,
                )?;
                (res.weights, res.iterations)
            };
            let stats = extract(&weights);
            grid_results.push((stats.2, target, weights, iterations));
            if stats.2 > grid_results[best_grid].0 {
                best_grid = step;
            }
        }

        let first = best_grid.saturating_sub(1);
        let last = (best_grid + 1).min(grid_steps);
        let mut lo = grid_results[first].1;
        let mut hi = grid_results[last].1;
        let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
        let mut c = hi - inv_phi * (hi - lo);
        let mut d = lo + inv_phi * (hi - lo);
        let eval_target = |target: f64| -> Result<(f64, Array1<f64>, usize), GreenersError> {
            if (target - r_min_var).abs() <= CONSTRAINT_TOL * (1.0 + r_min_var.abs()) {
                let stats = extract(&min_var.weights);
                return Ok((stats.2, min_var.weights.clone(), min_var.iterations));
            }
            if (target - r_max_ret).abs() <= CONSTRAINT_TOL * (1.0 + r_max_ret.abs()) {
                let stats = extract(&w_max_ret);
                return Ok((stats.2, w_max_ret.clone(), 0));
            }
            let res = Self::target_return_with_constraints(
                expected_returns,
                cov,
                target,
                risk_free_rate,
                constraints,
            )?;
            let stats = extract(&res.weights);
            Ok((stats.2, res.weights, res.iterations))
        };

        let (mut fc, mut wc, mut ic) = eval_target(c)?;
        let (mut fd, mut wd, mut id) = eval_target(d)?;
        for _ in 0..40 {
            if (hi - lo).abs() <= 1e-11 * (1.0 + r_min_var.abs().max(r_max_ret.abs())) {
                break;
            }
            if fc > fd {
                hi = d;
                d = c;
                fd = fc;
                wd = wc;
                id = ic;
                c = hi - inv_phi * (hi - lo);
                let (new_fc, new_wc, new_ic) = eval_target(c)?;
                fc = new_fc;
                wc = new_wc;
                ic = new_ic;
            } else {
                lo = c;
                c = d;
                fc = fd;
                wc = wd;
                ic = id;
                d = lo + inv_phi * (hi - lo);
                let (new_fd, new_wd, new_id) = eval_target(d)?;
                fd = new_fd;
                wd = new_wd;
                id = new_id;
            }
        }
        for (value, weights, iterations) in [(fc, &wc, ic), (fd, &wd, id)] {
            if value > best_sharpe {
                best_sharpe = value;
                best_weights = weights.clone();
                best_iterations = iterations;
            }
        }
        for (value, _, weights, iterations) in grid_results {
            if value > best_sharpe {
                best_sharpe = value;
                best_weights = weights;
                best_iterations = iterations;
            }
        }

        Ok(build_result(
            best_weights,
            Some(expected_returns),
            Some(risk_free_rate),
            None,
            cov,
            n_assets,
            best_iterations,
        ))
    }

    /// Minimum-variance portfolio achieving a target expected return
    /// under long-only constraints.
    pub fn target_return(
        expected_returns: &Array1<f64>,
        cov: &Array2<f64>,
        target_return: f64,
        risk_free_rate: f64,
    ) -> Result<MarkowitzResult, GreenersError> {
        let constraints = PortfolioConstraints::long_only(expected_returns.len());
        Self::target_return_with_constraints(
            expected_returns,
            cov,
            target_return,
            risk_free_rate,
            &constraints,
        )
    }

    /// Minimum-variance portfolio achieving a target expected return
    /// under explicit box and budget constraints.
    pub fn target_return_with_constraints(
        expected_returns: &Array1<f64>,
        cov: &Array2<f64>,
        target_return: f64,
        risk_free_rate: f64,
        constraints: &PortfolioConstraints,
    ) -> Result<MarkowitzResult, GreenersError> {
        let n_assets = validate_square_covariance(cov)?;
        validate_expected_returns(expected_returns, n_assets)?;
        validate_risk_free_rate(risk_free_rate)?;
        constraints.validate(n_assets)?;
        if !target_return.is_finite() {
            return Err(GreenersError::InvalidOperation(
                "target_return must be finite".to_string(),
            ));
        }
        let (q, _scale) = prepare_covariance(cov)?;

        let (w_min_ret, r_min_ret) = extreme_return_weights(expected_returns, constraints, false)?;
        let (w_max_ret, r_max_ret) = extreme_return_weights(expected_returns, constraints, true)?;
        let tol_r = 1e-9 * (1.0 + r_min_ret.abs().max(r_max_ret.abs()));
        if target_return < r_min_ret - tol_r || target_return > r_max_ret + tol_r {
            return Err(GreenersError::InvalidOperation(format!(
                "Target return {target_return} is outside the feasible range [{r_min_ret}, {r_max_ret}]"
            )));
        }
        let target = target_return.clamp(r_min_ret, r_max_ret);

        if (r_max_ret - r_min_ret).abs() <= 1e-14 * (1.0 + r_min_ret.abs()) {
            return Ok(build_result(
                w_min_ret,
                Some(expected_returns),
                Some(risk_free_rate),
                Some(target),
                cov,
                n_assets,
                0,
            ));
        }

        if (target - r_min_ret).abs() <= tol_r {
            return Ok(build_result(
                w_min_ret,
                Some(expected_returns),
                Some(risk_free_rate),
                Some(target),
                cov,
                n_assets,
                0,
            ));
        }
        if (target - r_max_ret).abs() <= tol_r {
            let stats = build_result(
                w_max_ret,
                Some(expected_returns),
                Some(risk_free_rate),
                Some(target),
                cov,
                n_assets,
                0,
            );
            return Ok(stats);
        }

        let frac = ((target - r_min_ret) / (r_max_ret - r_min_ret)).clamp(0.0, 1.0);
        let mut x0 = Array1::zeros(n_assets);
        for i in 0..n_assets {
            x0[i] = w_min_ret[i] + frac * (w_max_ret[i] - w_min_ret[i]);
        }

        // First try the direct active-set QP with both equality constraints
        // (budget and target return). If the active set leaves the equality
        // rows dependent, fall back to a lambda-bisection utility solve.
        let mut a = Array2::zeros((2, n_assets));
        for i in 0..n_assets {
            a[[0, i]] = 1.0;
            a[[1, i]] = expected_returns[i];
        }
        let b = Array1::from_vec(vec![constraints.budget, target]);
        let linear = Array1::zeros(n_assets);
        let direct = solve_box_qp(
            &q,
            &linear,
            &a,
            &b,
            &constraints.lower_bounds,
            &constraints.upper_bounds,
            &x0,
            MAX_ITER,
        );
        let (weights, iterations) = match direct {
            Ok(sol) => (sol.weights, sol.iterations),
            Err(_) => solve_target_utility(
                expected_returns,
                &q,
                constraints,
                target,
                r_min_ret,
                r_max_ret,
            )?,
        };

        Ok(build_result(
            weights,
            Some(expected_returns),
            Some(risk_free_rate),
            Some(target),
            cov,
            n_assets,
            iterations,
        ))
    }

    /// Efficient frontier under long-only constraints.
    ///
    /// Returns `n_points` minimum-variance portfolios with equally spaced
    /// target returns from the global minimum-variance return to the maximum
    /// achievable return under the constraints. `n_points` must be at least 2.
    pub fn efficient_frontier(
        expected_returns: &Array1<f64>,
        cov: &Array2<f64>,
        risk_free_rate: f64,
        n_points: usize,
    ) -> Result<Vec<MarkowitzResult>, GreenersError> {
        let constraints = PortfolioConstraints::long_only(expected_returns.len());
        Self::efficient_frontier_with_constraints(
            expected_returns,
            cov,
            risk_free_rate,
            n_points,
            &constraints,
        )
    }

    /// Efficient frontier under explicit box and budget constraints.
    pub fn efficient_frontier_with_constraints(
        expected_returns: &Array1<f64>,
        cov: &Array2<f64>,
        risk_free_rate: f64,
        n_points: usize,
        constraints: &PortfolioConstraints,
    ) -> Result<Vec<MarkowitzResult>, GreenersError> {
        let n_assets = validate_square_covariance(cov)?;
        validate_expected_returns(expected_returns, n_assets)?;
        validate_risk_free_rate(risk_free_rate)?;
        constraints.validate(n_assets)?;
        if n_points < 2 {
            return Err(GreenersError::InvalidOperation(
                "n_points must be at least 2".to_string(),
            ));
        }

        let min_var = Self::min_variance_with_constraints(cov, constraints)?;
        let r_start = expected_returns.dot(&min_var.weights);
        let (_w_max, r_end) = extreme_return_weights(expected_returns, constraints, true)?;
        let r_end = r_end.max(r_start);
        let mut frontier = Vec::with_capacity(n_points);

        for j in 0..n_points {
            let frac = j as f64 / (n_points - 1) as f64;
            let target = r_start + frac * (r_end - r_start);
            if j == 0 {
                frontier.push(build_result(
                    min_var.weights.clone(),
                    Some(expected_returns),
                    Some(risk_free_rate),
                    Some(r_start),
                    cov,
                    n_assets,
                    min_var.iterations,
                ));
            } else if j == n_points - 1 && (r_end - r_start).abs() <= 1e-14 {
                frontier.push(build_result(
                    min_var.weights.clone(),
                    Some(expected_returns),
                    Some(risk_free_rate),
                    Some(r_end),
                    cov,
                    n_assets,
                    min_var.iterations,
                ));
            } else {
                frontier.push(Self::target_return_with_constraints(
                    expected_returns,
                    cov,
                    target,
                    risk_free_rate,
                    constraints,
                )?);
            }
        }
        Ok(frontier)
    }

    /// Heuristic cardinality pruning by weight threshold and tracking error.
    ///
    /// Tries a ladder of weight cutoffs, zeroes weights below each cutoff,
    /// renormalizes the remaining weights to sum to one, and evaluates the
    /// tracking error against the original weights using `cov`. Among
    /// candidates with at most `max_positions` positive positions it selects
    /// the fewest positions satisfying `tracking_error_target` (or the
    /// smallest tracking error fallback). This is a deterministic heuristic,
    /// not an exact cardinality-constrained optimizer.
    pub fn prune_by_tracking_error(
        weights: &Array1<f64>,
        cov: &Array2<f64>,
        max_positions: usize,
        tracking_error_target: f64,
    ) -> Result<CardinalityPruningResult, GreenersError> {
        let n_assets = validate_square_covariance(cov)?;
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
        if max_positions < 1 {
            return Err(GreenersError::InvalidOperation(
                "max_positions must be at least 1".to_string(),
            ));
        }
        if !tracking_error_target.is_finite() || tracking_error_target < 0.0 {
            return Err(GreenersError::InvalidOperation(
                "tracking_error_target must be a finite non-negative number".to_string(),
            ));
        }
        if weights.sum() <= 0.0 {
            return Err(GreenersError::InvalidOperation(
                "Portfolio weights must have a positive sum".to_string(),
            ));
        }

        const THRESHOLDS: [f64; 17] = [
            0.0, 0.001, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.075,
            0.10, 0.15, 0.20, 0.30,
        ];
        let mut best: Option<(Array1<f64>, usize, f64, f64)> = None;
        let mut fallback: Option<(Array1<f64>, usize, f64, f64)> = None;

        for &threshold in &THRESHOLDS {
            let mut tmp = Array1::zeros(n_assets);
            let mut sum = 0.0;
            let mut count = 0usize;
            for i in 0..n_assets {
                let w = weights[i];
                if w >= threshold && w > 0.0 {
                    tmp[i] = w;
                    sum += w;
                    count += 1;
                }
            }
            if sum <= 0.0 || count > max_positions || count == 0 {
                continue;
            }
            let candidate = &tmp / sum;
            let mut diff = Array1::zeros(n_assets);
            for i in 0..n_assets {
                diff[i] = candidate[i] - weights[i];
            }
            let variance = portfolio_variance(&diff, cov);
            let te = if variance > 0.0 { variance.sqrt() } else { 0.0 };
            let is_better_fallback = fallback
                .as_ref()
                .is_none_or(|(_, _, best_te, _)| te < *best_te);
            if is_better_fallback {
                fallback = Some((candidate.clone(), count, te, threshold));
            }
            if te <= tracking_error_target + 1e-12 {
                let is_better = match &best {
                    None => true,
                    Some((_, best_count, best_te, _)) => {
                        count < *best_count || (count == *best_count && te < *best_te - 1e-15)
                    }
                };
                if is_better {
                    best = Some((candidate, count, te, threshold));
                }
            }
        }

        let selected = if let Some((w, count, te, threshold)) = best {
            CardinalityPruningResult {
                weights: w,
                n_positions: count,
                tracking_error: te,
                threshold,
                max_positions,
                tracking_error_target,
                meets_target: true,
                used_fallback: false,
                n_assets,
            }
        } else if let Some((w, count, te, threshold)) = fallback {
            CardinalityPruningResult {
                weights: w,
                n_positions: count,
                tracking_error: te,
                threshold,
                max_positions,
                tracking_error_target,
                meets_target: te <= tracking_error_target + 1e-12,
                used_fallback: true,
                n_assets,
            }
        } else {
            // No threshold candidate respected max_positions; keep the top-k
            // positive weights as a deterministic fallback.
            let mut order: Vec<usize> = (0..n_assets).filter(|&i| weights[i] > 0.0).collect();
            order.sort_by(|&a, &b| {
                weights[b]
                    .partial_cmp(&weights[a])
                    .unwrap_or(Ordering::Equal)
            });
            let mut candidate = Array1::zeros(n_assets);
            let mut sum = 0.0;
            let mut count = 0usize;
            for &idx in &order {
                if count >= max_positions {
                    break;
                }
                candidate[idx] = weights[idx];
                sum += weights[idx];
                count += 1;
            }
            if count == 0 || sum <= 0.0 {
                return Err(GreenersError::InvalidOperation(
                    "Could not prune weights to a positive portfolio".to_string(),
                ));
            }
            candidate /= sum;
            let mut diff = Array1::zeros(n_assets);
            for i in 0..n_assets {
                diff[i] = candidate[i] - weights[i];
            }
            let variance = portfolio_variance(&diff, cov);
            let te = if variance > 0.0 { variance.sqrt() } else { 0.0 };
            let threshold = order
                .iter()
                .take(count)
                .map(|&idx| weights[idx])
                .fold(f64::INFINITY, f64::min);
            CardinalityPruningResult {
                weights: candidate,
                n_positions: count,
                tracking_error: te,
                threshold,
                max_positions,
                tracking_error_target,
                meets_target: te <= tracking_error_target + 1e-12,
                used_fallback: true,
                n_assets,
            }
        };
        Ok(selected)
    }
}

pub(crate) fn validate_square_covariance(cov: &Array2<f64>) -> Result<usize, GreenersError> {
    let (rows, cols) = cov.dim();
    if rows == 0 || rows != cols {
        return Err(GreenersError::ShapeMismatch(format!(
            "Covariance matrix must be non-empty and square, got {}x{}",
            rows, cols
        )));
    }
    for &v in cov.iter() {
        if !v.is_finite() {
            return Err(GreenersError::InvalidOperation(
                "Covariance matrix contains non-finite values".to_string(),
            ));
        }
    }
    let mut max_abs = 0.0_f64;
    for &v in cov.iter() {
        max_abs = max_abs.max(v.abs());
    }
    let sym_tol = 1e-8 * (1.0 + max_abs);
    for i in 0..rows {
        if cov[[i, i]] < -sym_tol {
            return Err(GreenersError::InvalidOperation(format!(
                "Covariance matrix has a negative variance for asset {}: {}",
                i + 1,
                cov[[i, i]]
            )));
        }
        for j in (i + 1)..cols {
            if (cov[[i, j]] - cov[[j, i]]).abs() > sym_tol {
                return Err(GreenersError::InvalidOperation(
                    "Covariance matrix must be symmetric".to_string(),
                ));
            }
        }
    }
    Ok(rows)
}

fn validate_expected_returns(
    expected_returns: &Array1<f64>,
    n_assets: usize,
) -> Result<(), GreenersError> {
    if expected_returns.len() != n_assets {
        return Err(GreenersError::ShapeMismatch(format!(
            "Expected returns has {} elements but covariance is {}x{}",
            expected_returns.len(),
            n_assets,
            n_assets
        )));
    }
    if expected_returns.iter().any(|v| !v.is_finite()) {
        return Err(GreenersError::InvalidOperation(
            "Expected returns contains non-finite values".to_string(),
        ));
    }
    Ok(())
}

fn validate_risk_free_rate(risk_free_rate: f64) -> Result<(), GreenersError> {
    if !risk_free_rate.is_finite() {
        return Err(GreenersError::InvalidOperation(
            "risk_free_rate must be finite".to_string(),
        ));
    }
    Ok(())
}

fn prepare_covariance(cov: &Array2<f64>) -> Result<(Array2<f64>, f64), GreenersError> {
    let n = cov.nrows();
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(cov[[i, i]].max(0.0));
    }
    let scale = if max_diag > 0.0 { max_diag } else { 1.0 };
    let mut q = Array2::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            q[[i, j]] = 0.5 * (cov[[i, j]] + cov[[j, i]]) / scale;
        }
        q[[i, i]] += RIDGE;
    }
    Ok((q, scale))
}

fn portfolio_variance(weights: &Array1<f64>, cov: &Array2<f64>) -> f64 {
    let cw = cov.dot(weights);
    weights.dot(&cw)
}

fn sharpe_value(expected_return: f64, risk_free_rate: f64, volatility: f64) -> f64 {
    if volatility > 1e-15 {
        (expected_return - risk_free_rate) / volatility
    } else if expected_return - risk_free_rate >= 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    }
}

fn build_result(
    weights: Array1<f64>,
    expected_returns: Option<&Array1<f64>>,
    risk_free_rate: Option<f64>,
    target_return: Option<f64>,
    cov: &Array2<f64>,
    n_assets: usize,
    iterations: usize,
) -> MarkowitzResult {
    let variance = portfolio_variance(&weights, cov).max(0.0);
    let volatility = variance.sqrt();
    let expected_return = expected_returns.map(|er| er.dot(&weights));
    let sharpe_ratio = match (expected_return, risk_free_rate) {
        (Some(er), Some(rf)) => Some(sharpe_value(er, rf, volatility)),
        _ => None,
    };
    MarkowitzResult {
        weights,
        expected_return,
        variance,
        volatility,
        sharpe_ratio,
        target_return,
        n_assets,
        iterations,
        converged: true,
    }
}

fn extreme_return_weights(
    expected_returns: &Array1<f64>,
    constraints: &PortfolioConstraints,
    maximize: bool,
) -> Result<(Array1<f64>, f64), GreenersError> {
    let n = expected_returns.len();
    constraints.validate(n)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let cmp = expected_returns[a]
            .partial_cmp(&expected_returns[b])
            .unwrap_or(Ordering::Equal);
        if maximize {
            cmp.reverse()
        } else {
            cmp
        }
    });
    let mut weights = constraints.lower_bounds.clone();
    let mut remaining = constraints.budget - weights.sum();
    let tol = CONSTRAINT_TOL * (1.0 + constraints.budget.abs());
    for idx in order {
        if remaining <= tol {
            break;
        }
        let room = (constraints.upper_bounds[idx] - constraints.lower_bounds[idx]).max(0.0);
        let add = remaining.min(room);
        weights[idx] += add;
        remaining -= add;
    }
    if remaining > tol * 10.0 {
        return Err(GreenersError::InvalidOperation(
            "Could not allocate budget within bounds".to_string(),
        ));
    }
    let ret = expected_returns.dot(&weights);
    Ok((weights, ret))
}

fn project_box_budget(
    v: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    budget: f64,
) -> Result<Array1<f64>, GreenersError> {
    let n = v.len();
    if lower.len() != n || upper.len() != n {
        return Err(GreenersError::ShapeMismatch(
            "Projection input dimensions do not match".to_string(),
        ));
    }
    let min_sum = lower.sum();
    let max_sum = upper.sum();
    let tol = CONSTRAINT_TOL * (1.0 + budget.abs());
    if min_sum > budget + tol || max_sum < budget - tol {
        return Err(GreenersError::InvalidOperation(
            "Infeasible box constraints for budget".to_string(),
        ));
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..n {
        lo = lo.min(v[i] - upper[i]);
        hi = hi.max(v[i] - lower[i]);
    }
    lo -= 1.0;
    hi += 1.0;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let mut sum = 0.0;
        for i in 0..n {
            sum += (v[i] - mid).clamp(lower[i], upper[i]);
        }
        if sum > budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mid = 0.5 * (lo + hi);
    let mut out = Array1::zeros(n);
    for i in 0..n {
        out[i] = (v[i] - mid).clamp(lower[i], upper[i]);
    }
    Ok(out)
}

#[derive(Clone)]
struct QpSolution {
    weights: Array1<f64>,
    iterations: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundState {
    Free,
    Lower,
    Upper,
}

#[allow(clippy::too_many_arguments)]
fn solve_box_qp(
    q: &Array2<f64>,
    linear: &Array1<f64>,
    a: &Array2<f64>,
    b: &Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    x0: &Array1<f64>,
    max_iter: usize,
) -> Result<QpSolution, GreenersError> {
    let n = q.nrows();
    let k = a.nrows();
    if q.ncols() != n
        || linear.len() != n
        || a.ncols() != n
        || b.len() != k
        || lower.len() != n
        || upper.len() != n
        || x0.len() != n
    {
        return Err(GreenersError::ShapeMismatch(
            "QP dimensions are inconsistent".to_string(),
        ));
    }

    let mut x = x0.clone();
    let feas_tol = 1e-8 * (1.0 + b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    let ax = a.dot(&x);
    for r in 0..k {
        if (ax[r] - b[r]).abs() > feas_tol {
            return Err(GreenersError::InvalidOperation(
                "Initial QP point violates equality constraints".to_string(),
            ));
        }
    }
    for i in 0..n {
        if !x[i].is_finite() || x[i] < lower[i] - feas_tol || x[i] > upper[i] + feas_tol {
            return Err(GreenersError::InvalidOperation(
                "Initial QP point violates box constraints".to_string(),
            ));
        }
        x[i] = x[i].clamp(lower[i], upper[i]);
    }

    let mut state = vec![BoundState::Free; n];
    for i in 0..n {
        let span = upper[i] - lower[i];
        if span <= 1e-14 || x[i] <= lower[i] + 1e-12 {
            state[i] = BoundState::Lower;
            x[i] = lower[i];
        } else if x[i] >= upper[i] - 1e-12 {
            state[i] = BoundState::Upper;
            x[i] = upper[i];
        }
    }

    for iteration in 0..max_iter {
        let free: Vec<usize> = (0..n)
            .filter(|&i| matches!(state[i], BoundState::Free))
            .collect();
        if free.is_empty() {
            return Ok(QpSolution {
                weights: x,
                iterations: iteration,
            });
        }
        let nf = free.len();
        let dim = nf + k;
        let mut kmat = Array2::zeros((dim, dim));
        let mut rhs = Array1::zeros(dim);

        for (ri, &fi) in free.iter().enumerate() {
            let mut fixed_contrib = 0.0;
            for j in 0..n {
                if !matches!(state[j], BoundState::Free) {
                    fixed_contrib += q[[fi, j]] * x[j];
                }
            }
            rhs[ri] = linear[fi] - fixed_contrib;
            for (cj, &fj) in free.iter().enumerate() {
                kmat[[ri, cj]] = q[[fi, fj]];
            }
            for r in 0..k {
                let val = a[[r, fi]];
                kmat[[ri, nf + r]] = val;
                kmat[[nf + r, ri]] = val;
            }
        }
        for r in 0..k {
            let mut fixed_contrib = 0.0;
            for j in 0..n {
                if !matches!(state[j], BoundState::Free) {
                    fixed_contrib += a[[r, j]] * x[j];
                }
            }
            rhs[nf + r] = b[r] - fixed_contrib;
        }

        let sol = solve_kkt(&kmat, &rhs, nf)?;

        let mut candidate_hits_bound = false;
        for (ri, &fi) in free.iter().enumerate() {
            if sol[ri] < lower[fi] - 1e-11 || sol[ri] > upper[fi] + 1e-11 {
                candidate_hits_bound = true;
                break;
            }
        }

        if candidate_hits_bound {
            let mut best_alpha = 1.0_f64;
            for (ri, &fi) in free.iter().enumerate() {
                let delta = sol[ri] - x[fi];
                if delta > 1e-15 {
                    let alpha = (upper[fi] - x[fi]) / delta;
                    if alpha < best_alpha {
                        best_alpha = alpha;
                    }
                } else if delta < -1e-15 {
                    let alpha = (lower[fi] - x[fi]) / delta;
                    if alpha < best_alpha {
                        best_alpha = alpha;
                    }
                }
            }
            let alpha = best_alpha.clamp(0.0, 1.0);
            for (ri, &fi) in free.iter().enumerate() {
                let delta = sol[ri] - x[fi];
                x[fi] = (x[fi] + alpha * delta).clamp(lower[fi], upper[fi]);
            }
            let mut added = false;
            for &fi in &free {
                if x[fi] <= lower[fi] + 1e-11 {
                    state[fi] = BoundState::Lower;
                    x[fi] = lower[fi];
                    added = true;
                } else if x[fi] >= upper[fi] - 1e-11 {
                    state[fi] = BoundState::Upper;
                    x[fi] = upper[fi];
                    added = true;
                }
            }
            if !added {
                return Err(GreenersError::OptimizationFailed);
            }
            continue;
        }

        for (ri, &fi) in free.iter().enumerate() {
            x[fi] = sol[ri].clamp(lower[fi], upper[fi]);
        }

        let mut newly_active = false;
        for &fi in &free {
            if x[fi] <= lower[fi] + 1e-12 {
                state[fi] = BoundState::Lower;
                x[fi] = lower[fi];
                newly_active = true;
            } else if x[fi] >= upper[fi] - 1e-12 {
                state[fi] = BoundState::Upper;
                x[fi] = upper[fi];
                newly_active = true;
            }
        }
        if newly_active {
            continue;
        }

        let qx = q.dot(&x);
        let mut violating: Option<(usize, f64)> = None;
        for i in 0..n {
            let violation = match state[i] {
                BoundState::Free => continue,
                BoundState::Lower => {
                    let mut projected = qx[i] - linear[i];
                    for r in 0..k {
                        projected += a[[r, i]] * sol[nf + r];
                    }
                    -projected
                }
                BoundState::Upper => {
                    let mut projected = qx[i] - linear[i];
                    for r in 0..k {
                        projected += a[[r, i]] * sol[nf + r];
                    }
                    projected
                }
            };
            if violation > 1e-9 && violating.is_none_or(|(_, v)| violation > v) {
                violating = Some((i, violation));
            }
        }
        if let Some((idx, _)) = violating {
            state[idx] = BoundState::Free;
        } else {
            return Ok(QpSolution {
                weights: x,
                iterations: iteration + 1,
            });
        }
    }
    Err(GreenersError::OptimizationFailed)
}

fn solve_kkt(
    kmat: &Array2<f64>,
    rhs: &Array1<f64>,
    nf: usize,
) -> Result<Array1<f64>, GreenersError> {
    if let Ok(sol) = solve_linear_system(kmat, rhs) {
        return Ok(sol);
    }
    let mut working = kmat.clone();
    for &ridge in &[1e-12, 1e-10, 1e-8, 1e-6] {
        for i in 0..nf {
            working[[i, i]] += ridge;
        }
        if let Ok(sol) = solve_linear_system(&working, rhs) {
            return Ok(sol);
        }
    }
    Err(GreenersError::SingularMatrix)
}

fn solve_linear_system(a: &Array2<f64>, b: &Array1<f64>) -> Result<Array1<f64>, GreenersError> {
    let n = a.nrows();
    if a.ncols() != n || b.len() != n {
        return Err(GreenersError::ShapeMismatch(
            "Linear system dimensions do not match".to_string(),
        ));
    }
    let mut m = a.clone();
    let mut rhs = b.clone();
    for col in 0..n {
        let mut pivot = col;
        let mut max_val = m[[col, col]].abs();
        for row in (col + 1)..n {
            let val = m[[row, col]].abs();
            if val > max_val {
                max_val = val;
                pivot = row;
            }
        }
        if max_val < 1e-13 {
            return Err(GreenersError::SingularMatrix);
        }
        if pivot != col {
            for c in col..n {
                let tmp = m[[col, c]];
                m[[col, c]] = m[[pivot, c]];
                m[[pivot, c]] = tmp;
            }
            let tmp = rhs[col];
            rhs[col] = rhs[pivot];
            rhs[pivot] = tmp;
        }
        let pivot_val = m[[col, col]];
        for row in (col + 1)..n {
            let factor = m[[row, col]] / pivot_val;
            if factor.abs() > 0.0 {
                m[[row, col]] = 0.0;
                for c in (col + 1)..n {
                    m[[row, c]] -= factor * m[[col, c]];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
    }
    let mut x = Array1::zeros(n);
    for row in (0..n).rev() {
        let mut sum = rhs[row];
        for col in (row + 1)..n {
            sum -= m[[row, col]] * x[col];
        }
        x[row] = sum / m[[row, row]];
    }
    Ok(x)
}

fn solve_target_utility(
    expected_returns: &Array1<f64>,
    q: &Array2<f64>,
    constraints: &PortfolioConstraints,
    target: f64,
    r_min: f64,
    r_max: f64,
) -> Result<(Array1<f64>, usize), GreenersError> {
    let n = expected_returns.len();
    let a = Array2::from_elem((1, n), 1.0);
    let b = Array1::from_elem(1, constraints.budget);
    let x0 = project_box_budget(
        &Array1::from_elem(n, constraints.budget / n as f64),
        &constraints.lower_bounds,
        &constraints.upper_bounds,
        constraints.budget,
    )?;
    let solve_lambda = |lambda: f64| -> Result<QpSolution, GreenersError> {
        let linear = expected_returns.mapv(|v| lambda * v);
        solve_box_qp(
            q,
            &linear,
            &a,
            &b,
            &constraints.lower_bounds,
            &constraints.upper_bounds,
            &x0,
            MAX_ITER,
        )
    };
    let tol = 1e-9 * (1.0 + target.abs());
    let mut total_iters = 0usize;
    let mut best = solve_lambda(0.0)?;
    total_iters += best.iterations;
    let r0 = expected_returns.dot(&best.weights);
    let mut best_err = (r0 - target).abs();
    if best_err <= tol {
        return Ok((best.weights, total_iters));
    }

    let (mut lo, mut hi) = if target > r0 {
        (0.0_f64, 1.0_f64)
    } else {
        (-1.0_f64, 0.0_f64)
    };
    let mut bracket_found = false;
    for _ in 0..100 {
        let sol = solve_lambda(if target > r0 { hi } else { lo })?;
        total_iters += sol.iterations;
        let r = expected_returns.dot(&sol.weights);
        let err = (r - target).abs();
        if err < best_err {
            best_err = err;
            best = sol;
        }
        if target > r0 {
            if r >= target - tol {
                bracket_found = true;
                break;
            }
            if r >= r_max - tol * 10.0 {
                bracket_found = true;
                break;
            }
            lo = hi;
            hi *= 4.0;
            if hi > 1e12 {
                break;
            }
        } else {
            if r <= target + tol {
                bracket_found = true;
                break;
            }
            if r <= r_min + tol * 10.0 {
                bracket_found = true;
                break;
            }
            hi = lo;
            lo *= 4.0;
            if lo < -1e12 {
                break;
            }
        }
    }
    if best_err <= tol {
        return Ok((best.weights, total_iters));
    }
    if !bracket_found {
        return Err(GreenersError::OptimizationFailed);
    }

    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let sol = solve_lambda(mid)?;
        total_iters += sol.iterations;
        let r = expected_returns.dot(&sol.weights);
        let err = (r - target).abs();
        if err < best_err {
            best_err = err;
            best = sol.clone();
        }
        if err <= tol {
            return Ok((sol.weights, total_iters));
        }
        if r < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((best.weights, total_iters))
}
