use frenchrs::{Markowitz, PortfolioConstraints};
use ndarray::{array, Array1, Array2};

fn diag_cov(values: &[f64]) -> Array2<f64> {
    let n = values.len();
    let mut cov = Array2::zeros((n, n));
    for (i, &v) in values.iter().enumerate() {
        cov[[i, i]] = v;
    }
    cov
}

#[test]
fn test_min_variance_two_assets_analytic() {
    let cov = diag_cov(&[1.0, 4.0]);
    let result = Markowitz::min_variance(&cov).unwrap();

    assert!((result.weights[0] - 0.8).abs() < 1e-8);
    assert!((result.weights[1] - 0.2).abs() < 1e-8);
    assert!((result.variance - 0.8).abs() < 1e-8);
    assert!(result.expected_return.is_none());
    assert!(result.sharpe_ratio.is_none());
    assert!(result.converged);
    assert!(result.is_long_only(1e-10));
    assert!(result.is_fully_invested(1e-10));
}

#[test]
fn test_min_variance_identity_equal_weights() {
    let cov = diag_cov(&[1.0, 1.0, 1.0, 1.0]);
    let result = Markowitz::min_variance(&cov).unwrap();

    for &w in result.weights.iter() {
        assert!((w - 0.25).abs() < 1e-9);
    }
    assert!((result.variance - 0.25).abs() < 1e-9);
    assert!((result.volatility - 0.5).abs() < 1e-9);
}

#[test]
fn test_min_variance_with_caps() {
    let cov = diag_cov(&[1.0, 4.0]);
    let constraints = PortfolioConstraints::with_upper_bounds(array![0.5, 1.0]).unwrap();
    let result = Markowitz::min_variance_with_constraints(&cov, &constraints).unwrap();

    assert!((result.weights[0] - 0.5).abs() < 1e-8);
    assert!((result.weights[1] - 0.5).abs() < 1e-8);
    assert!((result.variance - 1.25).abs() < 1e-8);
    assert!(result.is_feasible(&constraints, 1e-10));
}

#[test]
fn test_min_variance_allows_short_when_bounds_permit() {
    // w* = [1.75, -0.75] under sum(w) = 1.
    let cov = array![[1.0, 1.9], [1.9, 4.0]];
    let long_only = Markowitz::min_variance(&cov).unwrap();
    assert!((long_only.weights[0] - 1.0).abs() < 1e-8);
    assert!(long_only.weights[1].abs() < 1e-8);

    let constraints =
        PortfolioConstraints::with_bounds(array![-2.0, -2.0], array![2.0, 2.0], 1.0).unwrap();
    let result = Markowitz::min_variance_with_constraints(&cov, &constraints).unwrap();
    assert!((result.weights[0] - 1.75).abs() < 1e-8);
    assert!((result.weights[1] + 0.75).abs() < 1e-8);
    assert!(result.is_feasible(&constraints, 1e-10));
}

#[test]
fn test_target_return_analytic() {
    let mu = array![1.0, 2.0];
    let cov = diag_cov(&[1.0, 1.0]);
    let result = Markowitz::target_return(&mu, &cov, 1.5, 0.0).unwrap();

    assert!((result.expected_return.unwrap() - 1.5).abs() < 1e-8);
    assert!((result.target_return.unwrap() - 1.5).abs() < 1e-8);
    assert!((result.weights[0] - 0.5).abs() < 1e-8);
    assert!((result.weights[1] - 0.5).abs() < 1e-8);
    assert!((result.variance - 0.5).abs() < 1e-8);
    assert!((result.sharpe_ratio.unwrap() - 1.5 / 0.5_f64.sqrt()).abs() < 1e-8);
}

#[test]
fn test_target_return_three_assets_beats_feasible_blend() {
    let mu = array![1.0, 2.0, 4.0];
    let cov = diag_cov(&[1.0, 1.0, 1.0]);
    let result = Markowitz::target_return(&mu, &cov, 2.5, 0.0).unwrap();

    assert!((result.expected_return.unwrap() - 2.5).abs() < 1e-8);
    assert!(result.is_long_only(1e-10));
    assert!(result.is_fully_invested(1e-10));
    // Feasible blend: 50% asset 1 (return 1) + 50% asset 3 (return 4).
    assert!(result.variance <= 0.5 + 1e-8);
    assert!(result.volatility <= 0.5_f64.sqrt() + 1e-8);
}

#[test]
fn test_target_return_at_extremes() {
    let mu = array![1.0, 2.0];
    let cov = diag_cov(&[1.0, 1.0]);

    let low = Markowitz::target_return(&mu, &cov, 1.0, 0.0).unwrap();
    assert!((low.weights[0] - 1.0).abs() < 1e-10);
    assert!(low.weights[1].abs() < 1e-10);

    let high = Markowitz::target_return(&mu, &cov, 2.0, 0.0).unwrap();
    assert!(high.weights[0].abs() < 1e-10);
    assert!((high.weights[1] - 1.0).abs() < 1e-10);
}

#[test]
fn test_target_return_out_of_range() {
    let mu = array![1.0, 2.0];
    let cov = diag_cov(&[1.0, 1.0]);
    assert!(Markowitz::target_return(&mu, &cov, 0.5, 0.0).is_err());
    assert!(Markowitz::target_return(&mu, &cov, 2.5, 0.0).is_err());
}

#[test]
fn test_max_sharpe_analytic() {
    let mu = array![0.05, 0.15];
    let cov = diag_cov(&[0.01, 0.01]);
    let rf = 0.03;
    let result = Markowitz::max_sharpe(&mu, &cov, rf).unwrap();

    // w_i proportional to (mu_i - rf) / sigma_i^2 => [1/7, 6/7].
    assert!((result.weights[0] - 1.0 / 7.0).abs() < 1e-4);
    assert!((result.weights[1] - 6.0 / 7.0).abs() < 1e-4);
    assert!(result.is_long_only(1e-10));
    assert!(result.is_fully_invested(1e-10));
    let expected_sharpe = (0.02_f64.powi(2) + 0.12_f64.powi(2)).sqrt() / 0.1;
    assert!((result.sharpe_ratio.unwrap() - expected_sharpe).abs() < 1e-4);
}

#[test]
fn test_max_sharpe_with_cap() {
    let mu = array![0.05, 0.15];
    let cov = diag_cov(&[0.01, 0.01]);
    let constraints = PortfolioConstraints::with_upper_bounds(array![0.7, 0.7]).unwrap();
    let result = Markowitz::max_sharpe_with_constraints(&mu, &cov, 0.03, &constraints).unwrap();

    assert!((result.weights[0] - 0.3).abs() < 1e-3);
    assert!((result.weights[1] - 0.7).abs() < 1e-3);
    assert!(result.is_feasible(&constraints, 1e-10));
    let cap_sharpe = result.sharpe_ratio.unwrap();
    let equal_sharpe = (0.10 - 0.03) / 0.1;
    assert!(cap_sharpe > equal_sharpe);
}

#[test]
fn test_max_sharpe_same_expected_returns_is_min_variance() {
    let mu = array![0.05, 0.05];
    let cov = diag_cov(&[0.04, 0.09]);
    let min_var = Markowitz::min_variance(&cov).unwrap();
    let result = Markowitz::max_sharpe(&mu, &cov, 0.02).unwrap();

    for i in 0..2 {
        assert!((result.weights[i] - min_var.weights[i]).abs() < 1e-8);
    }
    assert!((result.expected_return.unwrap() - 0.05).abs() < 1e-10);
}

#[test]
fn test_efficient_frontier() {
    let mu = array![0.05, 0.15, 0.25];
    let cov = diag_cov(&[0.04, 0.09, 0.16]);
    let frontier = Markowitz::efficient_frontier(&mu, &cov, 0.02, 5).unwrap();

    assert_eq!(frontier.len(), 5);
    let mut prev_return = f64::NEG_INFINITY;
    let mut prev_vol = f64::NEG_INFINITY;
    for point in &frontier {
        assert!(point.is_long_only(1e-10));
        assert!(point.is_fully_invested(1e-10));
        let target = point.target_return.unwrap();
        let expected = point.expected_return.unwrap();
        assert!((target - expected).abs() < 1e-6);
        assert!(expected >= prev_return - 1e-8);
        assert!(point.volatility >= prev_vol - 1e-6);
        prev_return = expected;
        prev_vol = point.volatility;
    }

    let min_var = Markowitz::min_variance(&cov).unwrap();
    let min_var_return = mu.dot(&min_var.weights);
    assert!((frontier[0].expected_return.unwrap() - min_var_return).abs() < 1e-8);
    assert!((frontier[4].expected_return.unwrap() - 0.25).abs() < 1e-6);
}

#[test]
fn test_efficient_frontier_invalid_points() {
    let mu = array![0.05, 0.15];
    let cov = diag_cov(&[0.04, 0.09]);
    assert!(Markowitz::efficient_frontier(&mu, &cov, 0.02, 1).is_err());
}

#[test]
fn test_constraints_validation() {
    assert!(PortfolioConstraints::with_caps(3, 0.2).is_err());
    assert!(PortfolioConstraints::with_upper_bounds(array![0.2, -0.1]).is_err());
    assert!(PortfolioConstraints::with_bounds(array![0.5, 0.0], array![0.4, 1.0], 1.0).is_err());
    assert!(PortfolioConstraints::with_bounds(array![0.0, 0.0], array![1.0, 1.0], 3.0).is_err());
    assert!(PortfolioConstraints::with_bounds(array![0.5, 0.5], array![1.0, 1.0], 0.5).is_err());

    let caps = PortfolioConstraints::with_caps(4, 0.3).unwrap();
    assert_eq!(caps.lower_bounds.len(), 4);
    assert_eq!(caps.upper_bounds.len(), 4);
    assert!((caps.budget - 1.0).abs() < 1e-12);
}

#[test]
fn test_invalid_covariance_and_inputs() {
    let mu = array![0.05, 0.15];
    assert!(Markowitz::min_variance(&Array2::zeros((2, 3))).is_err());
    assert!(Markowitz::min_variance(&array![[1.0, 0.5], [0.2, 1.0]]).is_err());
    assert!(Markowitz::min_variance(&array![[1.0, 0.0], [0.0, f64::NAN]]).is_err());
    assert!(Markowitz::min_variance(&array![[-1.0, 0.0], [0.0, 1.0]]).is_err());

    let cov = diag_cov(&[0.04, 0.09]);
    assert!(Markowitz::max_sharpe(&array![0.05], &cov, 0.02).is_err());
    assert!(Markowitz::max_sharpe(&array![0.05, f64::INFINITY], &cov, 0.02).is_err());
    assert!(Markowitz::max_sharpe(&mu, &cov, f64::NAN).is_err());

    let constraints = PortfolioConstraints::with_caps(3, 0.5).unwrap();
    assert!(Markowitz::min_variance_with_constraints(&cov, &constraints).is_err());
}

#[test]
fn test_sample_mean_covariance() {
    let returns = array![[0.01, 0.02], [0.03, 0.06], [0.05, 0.10]];
    let (mean, cov) = Markowitz::sample_mean_covariance(&returns, 12.0).unwrap();
    assert!((mean[0] - 0.36).abs() < 1e-12);
    assert!((mean[1] - 0.72).abs() < 1e-12);
    assert!((cov[[0, 0]] - 0.0048).abs() < 1e-12);
    assert!((cov[[0, 1]] - 0.0096).abs() < 1e-12);
    assert!((cov[[1, 1]] - 0.0192).abs() < 1e-12);

    let one_obs = array![[0.01, 0.02]];
    assert!(Markowitz::sample_mean_covariance(&one_obs, 12.0).is_err());
    let bad = array![[0.01, f64::NAN], [0.02, 0.03]];
    assert!(Markowitz::sample_mean_covariance(&bad, 12.0).is_err());
    assert!(Markowitz::sample_mean_covariance(&returns, 0.0).is_err());
}

#[test]
fn test_result_helpers_and_display() {
    let mu = array![0.05, 0.15];
    let cov = diag_cov(&[0.04, 0.09]);
    let result = Markowitz::max_sharpe(&mu, &cov, 0.02).unwrap();
    assert!((result.weights_sum() - 1.0).abs() < 1e-10);
    assert!(result.is_long_only(1e-10));
    assert!(result.is_fully_invested(1e-10));
    let text = format!("{result}");
    assert!(text.contains("MARKOWITZ"));
    assert!(text.contains("Sharpe Ratio"));
    let csv = result.to_csv_string();
    assert!(csv.contains("sharpe_ratio"));
    assert!(csv.contains("asset,weight"));
}

#[test]
fn test_projection_handles_binding_caps() {
    let mu = array![0.10, 0.20, 0.30];
    let cov = diag_cov(&[0.04, 0.04, 0.04]);
    let constraints = PortfolioConstraints::with_caps(3, 0.4).unwrap();
    let result = Markowitz::max_sharpe_with_constraints(&mu, &cov, 0.02, &constraints).unwrap();
    assert!(result.is_feasible(&constraints, 1e-8));
    assert!(result.weights.iter().all(|&w| w <= 0.4 + 1e-8));
}

#[test]
fn test_correlated_random_problem_and_frontier_consistency() {
    // Deterministic synthetic factor model: 240 observations, 10 assets.
    let n_obs = 240usize;
    let n_assets = 10usize;
    let mut seed = 123456789u64;
    let mut next = || -> f64 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (seed >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    };
    let mut returns = Array2::zeros((n_obs, n_assets));
    for t in 0..n_obs {
        let market = 0.004 + 0.06 * next() * 0.05;
        let hml = 0.015 * next();
        let smb = 0.015 * next();
        for i in 0..n_assets {
            let beta = 0.6 + 0.1 * i as f64;
            let loading = if i % 2 == 0 { 0.4 } else { -0.3 };
            returns[[t, i]] = 0.001
                + beta * market
                + loading * hml
                + 0.2 * smb
                + 0.005 * next()
                + 0.004 * (i as f64);
        }
    }
    let (mu, cov) = Markowitz::sample_mean_covariance(&returns, 12.0).unwrap();
    assert_eq!(mu.len(), n_assets);

    let min_var = Markowitz::min_variance(&cov).unwrap();
    assert!(min_var.is_long_only(1e-8));
    assert!(min_var.is_fully_invested(1e-8));

    let frontier = Markowitz::efficient_frontier(&mu, &cov, 0.02, 15).unwrap();
    assert_eq!(frontier.len(), 15);
    for pair in frontier.windows(2) {
        assert!(pair[0].expected_return.unwrap() <= pair[1].expected_return.unwrap() + 1e-8);
        assert!(pair[0].volatility <= pair[1].volatility + 1e-7);
    }
    for point in &frontier {
        assert!(point.is_long_only(1e-8));
        assert!(point.is_fully_invested(1e-8));
        assert!((point.expected_return.unwrap() - point.target_return.unwrap()).abs() < 1e-6);
    }

    let max_sharpe = Markowitz::max_sharpe(&mu, &cov, 0.02).unwrap();
    assert!(max_sharpe.is_long_only(1e-8));
    assert!(max_sharpe.is_fully_invested(1e-8));
    let best_frontier_sharpe = frontier
        .iter()
        .map(|p| p.sharpe_ratio.unwrap())
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(max_sharpe.sharpe_ratio.unwrap() >= best_frontier_sharpe - 1e-4);

    let constraints = PortfolioConstraints::with_caps(n_assets, 0.25).unwrap();
    let capped = Markowitz::max_sharpe_with_constraints(&mu, &cov, 0.02, &constraints).unwrap();
    assert!(capped.is_feasible(&constraints, 1e-8));
    let capped_frontier =
        Markowitz::efficient_frontier_with_constraints(&mu, &cov, 0.02, 9, &constraints).unwrap();
    assert_eq!(capped_frontier.len(), 9);
    let capped_best = capped_frontier
        .iter()
        .map(|p| p.sharpe_ratio.unwrap())
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(capped.sharpe_ratio.unwrap() >= capped_best - 1e-4);
}

#[test]
fn test_cardinality_pruning_heuristic() {
    let cov = diag_cov(&[1.0, 4.0, 9.0, 16.0]);
    let weights = array![0.4, 0.3, 0.2, 0.1];

    let full = Markowitz::prune_by_tracking_error(&weights, &cov, 4, 0.0).unwrap();
    assert_eq!(full.n_positions, 4);
    assert!(full.meets_target);
    assert!(!full.used_fallback);
    assert!(full.tracking_error.abs() < 1e-10);
    assert!(full.is_feasible_weights());

    let pruned = Markowitz::prune_by_tracking_error(&weights, &cov, 2, 1.2).unwrap();
    assert!(pruned.n_positions <= 2);
    assert!(pruned.n_positions >= 1);
    assert!(pruned.meets_target);
    assert!((pruned.weights.sum() - 1.0).abs() < 1e-10);
    assert!(pruned.weights.iter().all(|&w| w >= 0.0));
    assert_eq!(
        pruned.weights.iter().filter(|&&w| w > 0.0).count(),
        pruned.n_positions
    );

    let fallback = Markowitz::prune_by_tracking_error(&weights, &cov, 1, 0.0).unwrap();
    assert_eq!(fallback.n_positions, 1);
    assert!(fallback.used_fallback);
    assert!(!fallback.meets_target);
    assert!(fallback.tracking_error > 0.0);
    assert!((fallback.weights[0] - 1.0).abs() < 1e-10);
}

#[test]
fn test_cardinality_pruning_top_k_fallback_and_validation() {
    // Every weight is below the ladder after 0.10, so top-k fallback is needed.
    let cov = diag_cov(&[1.0; 10]);
    let weights = Array1::from_elem(10, 0.1);
    let result = Markowitz::prune_by_tracking_error(&weights, &cov, 1, 0.0).unwrap();
    assert_eq!(result.n_positions, 1);
    assert!(result.used_fallback);
    assert!(!result.meets_target);
    assert!((result.weights.sum() - 1.0).abs() < 1e-10);

    let cov4 = diag_cov(&[1.0, 4.0, 9.0, 16.0]);
    let weights4 = array![0.4, 0.3, 0.2, 0.1];
    assert!(Markowitz::prune_by_tracking_error(&weights4, &cov4, 0, 0.5).is_err());
    assert!(Markowitz::prune_by_tracking_error(&weights4, &cov4, 2, -0.1).is_err());
    assert!(Markowitz::prune_by_tracking_error(&array![0.5], &cov4, 2, 0.1).is_err());
    assert!(
        Markowitz::prune_by_tracking_error(&array![-0.1, -0.2, 0.0, 0.0], &cov4, 2, 0.1).is_err()
    );
    assert!(
        Markowitz::prune_by_tracking_error(&array![0.4, 0.3, 0.2, f64::NAN], &cov4, 2, 0.1)
            .is_err()
    );
}

trait CardinalityWeightsCheck {
    fn is_feasible_weights(&self) -> bool;
}
impl CardinalityWeightsCheck for frenchrs::CardinalityPruningResult {
    fn is_feasible_weights(&self) -> bool {
        (self.weights.sum() - 1.0).abs() < 1e-10
            && self.weights.iter().all(|&w| w >= 0.0)
            && self.weights.iter().filter(|&&w| w > 0.0).count() == self.n_positions
    }
}
