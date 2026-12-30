use frenchrs::{PortfolioMechanics, RollingCAPM};
use ndarray::{array, Array1, Array2};

#[test]
fn rolling_capm_beta_and_expected_returns_are_exact_for_scaled_market() {
    let market = array![0.01, -0.02, 0.03, 0.01, -0.01];
    let rf = array![0.0, 0.0, 0.0, 0.0, 0.0];
    let returns = Array2::from_shape_vec(
        (5, 2),
        vec![
            0.02, 0.01, -0.04, -0.02, 0.06, 0.03, 0.02, 0.01, -0.02, -0.01,
        ],
    )
    .unwrap();
    let betas = RollingCAPM::betas(&returns, &market, &rf, 0, 5).unwrap();
    assert!((betas[0] - 2.0).abs() < 1e-10);
    assert!((betas[1] - 1.0).abs() < 1e-10);
    let mu = RollingCAPM::expected_returns(&returns, &market, &rf, 0, 5, 0.01, 0.05).unwrap();
    assert!((mu[0] - 0.11).abs() < 1e-10);
    assert!((mu[1] - 0.06).abs() < 1e-10);
}

#[test]
fn rolling_capm_rolling_windows_and_turnover_costs() {
    let market = array![0.01, -0.02, 0.03, 0.01, -0.01];
    let rf = Array1::from_elem(5, 0.0);
    let returns = array![
        [0.02, 0.01],
        [-0.04, -0.02],
        [0.06, 0.03],
        [0.02, 0.01],
        [-0.02, -0.01]
    ];
    let windows = RollingCAPM::rolling_betas(&returns, &market, &rf, 3).unwrap();
    assert_eq!(windows.len(), 3);
    let rates = array![0.01, 0.01, 0.01];
    let expected =
        RollingCAPM::rolling_expected_returns(&returns, &market, &rf, 3, &rates, 0.05).unwrap();
    assert_eq!(expected.len(), 3);

    let previous = array![0.6, 0.4];
    let target = array![0.8, 0.2];
    let turnover = PortfolioMechanics::turnover(&previous, &target).unwrap();
    assert!((turnover - 0.2).abs() < 1e-12);
    let cost = PortfolioMechanics::transaction_cost(turnover, 10.0).unwrap();
    assert!((cost - 0.0002).abs() < 1e-12);
}

#[test]
fn portfolio_drift_preserves_weights_sum_and_log_return() {
    let weights = Array1::from_vec(vec![0.5, 0.5]);
    let log_returns = Array1::from_vec(vec![0.1, -0.1]);
    let step = PortfolioMechanics::drift_log_returns(&weights, &log_returns).unwrap();
    assert!((step.weights.sum() - 1.0).abs() < 1e-12);
    assert!(step.log_return.is_finite());
    let simple =
        PortfolioMechanics::drift_simple_returns(&weights, &Array1::from_vec(vec![0.1, -0.1]))
            .unwrap();
    assert!((simple.0 - 0.0).abs() < 1e-12);
    assert!((simple.1[0] - 0.55).abs() < 1e-12);
    assert!((simple.1[1] - 0.45).abs() < 1e-12);
}
