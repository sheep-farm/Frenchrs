use frenchrs::{Markowitz, PortfolioConstraints, PortfolioRisk};
use ndarray::{array, Array2};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n{}", "=".repeat(80));
    println!("MARKOWITZ MEAN-VARIANCE PORTFOLIO OPTIMIZATION");
    println!("{}", "=".repeat(80));

    let mu = array![0.05, 0.09, 0.14, 0.07];
    let cov = Array2::from_shape_vec(
        (4, 4),
        vec![
            0.0400, 0.0150, 0.0100, 0.0080, 0.0150, 0.0625, 0.0200, 0.0120, 0.0100, 0.0200, 0.0900,
            0.0180, 0.0080, 0.0120, 0.0180, 0.0500,
        ],
    )?;
    let rf = 0.02;

    let min_var = Markowitz::min_variance(&cov)?;
    println!("\n{min_var}");
    println!(
        "Expected return of min-variance portfolio: {:.4}",
        mu.dot(&min_var.weights)
    );

    let tangency = Markowitz::max_sharpe(&mu, &cov, rf)?;
    println!("\n{tangency}");

    let target = Markowitz::target_return(&mu, &cov, 0.10, rf)?;
    println!("\n{target}");

    let constraints = PortfolioConstraints::with_caps(mu.len(), 0.35)?;
    let capped = Markowitz::max_sharpe_with_constraints(&mu, &cov, rf, &constraints)?;
    println!("\nCapped max-Sharpe portfolio (max 35% per asset):\n{capped}");

    let frontier = Markowitz::efficient_frontier(&mu, &cov, rf, 6)?;
    println!(
        "\n{:<10} {:>14} {:>14} {:>12}",
        "Target", "Return", "Volatility", "Sharpe"
    );
    println!("{}", "-".repeat(54));
    for point in &frontier {
        println!(
            "{:<10.4} {:>14.4} {:>14.4} {:>12.4}",
            point.target_return.unwrap_or(f64::NAN),
            point.expected_return.unwrap_or(f64::NAN),
            point.volatility,
            point.sharpe_ratio.unwrap_or(f64::NAN)
        );
    }

    // Portfolio risk metrics and covariance risk contributions
    let port_returns = array![0.01, -0.02, 0.015, -0.005, 0.02, -0.01, 0.012, 0.004];
    let risk = PortfolioRisk::from_returns(&port_returns, rf, 252.0, 0.95)?;
    println!("\n{risk}");
    let contributions = PortfolioRisk::risk_contributions(&tangency.weights, &cov)?;
    println!(
        "Risk contributions of the max-Sharpe portfolio: {:?}",
        contributions.to_vec()
    );

    // Heuristic cardinality pruning by tracking error
    let pruned = Markowitz::prune_by_tracking_error(&tangency.weights, &cov, 2, 0.05)?;
    println!("\n{pruned}");

    // Estimate annualized moments from a returns matrix (rows = dates, columns = assets)
    let returns = array![
        [0.010, 0.020, 0.005, 0.015],
        [0.015, 0.010, 0.020, 0.005],
        [-0.005, 0.015, 0.010, 0.010],
        [0.020, -0.005, 0.030, 0.005],
        [0.010, 0.020, 0.015, 0.020],
    ];
    let (mu_est, cov_est) = Markowitz::sample_mean_covariance(&returns, 252.0)?;
    let estimated = Markowitz::max_sharpe(&mu_est, &cov_est, 0.02)?;
    println!(
        "\nEstimated max-Sharpe weights from 5x4 return sample: {:?}",
        estimated.weights.to_vec()
    );

    Ok(())
}
