use frenchrs::PortfolioRisk;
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
fn test_portfolio_risk_metrics_analytic() {
    let returns = array![0.01, -0.02, 0.03, -0.01, 0.0];
    let rf = 0.02;
    let periods = 252.0;
    let risk = PortfolioRisk::from_returns(&returns, rf, periods, 0.95).unwrap();

    assert_eq!(risk.n_obs, 5);
    assert!((risk.mean_return - 0.002).abs() < 1e-12);
    assert!((risk.annualized_return - 0.504).abs() < 1e-12);
    let expected_var = 0.00148 / 4.0 * periods;
    assert!((risk.variance - expected_var).abs() < 1e-12);
    assert!((risk.volatility - expected_var.sqrt()).abs() < 1e-12);
    let expected_sharpe = (0.504 - rf) / expected_var.sqrt();
    assert!((risk.sharpe_ratio - expected_sharpe).abs() < 1e-12);
    assert!((risk.var - 0.018).abs() < 1e-12);
    assert!((risk.cvar - 0.02).abs() < 1e-12);
    let expected_mdd = 1.0 - (-0.02_f64).exp();
    assert!((risk.max_drawdown - expected_mdd).abs() < 1e-10);
    assert!((risk.confidence_level - 0.95).abs() < 1e-12);
    assert!((risk.periods_per_year - periods).abs() < 1e-12);
    assert!((risk.risk_free_rate - rf).abs() < 1e-12);
}

#[test]
fn test_portfolio_risk_constant_positive_returns() {
    let returns = Array1::from_elem(10, 0.001);
    let risk = PortfolioRisk::from_returns(&returns, 0.0, 12.0, 0.95).unwrap();
    assert!(risk.volatility.abs() < 1e-12);
    assert!(risk.sharpe_ratio == 0.0);
    assert!(risk.var <= 0.0); // quantile is positive, so loss is negative
    assert!(risk.max_drawdown.abs() < 1e-12);
}

#[test]
fn test_portfolio_risk_validation() {
    let short = array![0.01];
    assert!(PortfolioRisk::from_returns(&short, 0.0, 252.0, 0.95).is_err());
    let bad = array![0.01, f64::NAN];
    assert!(PortfolioRisk::from_returns(&bad, 0.0, 252.0, 0.95).is_err());
    let returns = array![0.01, -0.01];
    assert!(PortfolioRisk::from_returns(&returns, 0.0, 0.0, 0.95).is_err());
    assert!(PortfolioRisk::from_returns(&returns, 0.0, 252.0, 1.0).is_err());
    assert!(PortfolioRisk::from_returns(&returns, f64::NAN, 252.0, 0.95).is_err());
}

#[test]
fn test_risk_contributions_analytic() {
    let cov = diag_cov(&[1.0, 4.0]);
    let weights = array![0.8, 0.2];
    let contrib = PortfolioRisk::risk_contributions(&weights, &cov).unwrap();
    assert!((contrib[0] - 0.8).abs() < 1e-12);
    assert!((contrib[1] - 0.2).abs() < 1e-12);
    assert!((contrib.sum() - 1.0).abs() < 1e-12);

    let zero_weights = array![0.0, 0.0];
    let zeros = PortfolioRisk::risk_contributions(&zero_weights, &cov).unwrap();
    assert!(zeros.iter().all(|v| v.abs() < 1e-15));
}

#[test]
fn test_risk_contributions_validation_and_display() {
    let cov = diag_cov(&[0.04, 0.09]);
    let weights = array![0.4, 0.6];
    let contrib = PortfolioRisk::risk_contributions(&weights, &cov).unwrap();
    assert!((contrib.sum() - 1.0).abs() < 1e-12);
    assert!(PortfolioRisk::risk_contributions(&array![1.0], &cov).is_err());
    assert!(PortfolioRisk::risk_contributions(&array![0.5, f64::NAN], &cov).is_err());
    assert!(PortfolioRisk::risk_contributions(&weights, &array![[1.0, 0.2], [0.3, 1.0]]).is_err());

    let returns = array![0.01, -0.02, 0.03, -0.01, 0.0];
    let risk = PortfolioRisk::from_returns(&returns, 0.02, 252.0, 0.95).unwrap();
    let text = format!("{risk}");
    assert!(text.contains("PORTFOLIO RISK"));
    assert!(text.contains("Historical VaR"));
    let csv = risk.to_csv_string();
    assert!(csv.contains("max_drawdown"));
    assert!(csv.contains("sharpe_ratio"));
}
