use crate::linalg::{LinalgError, Vector};

/// Mean Squared Error: (1/n) * sum((y_true - y_pred)^2)
pub fn mse(y_true: &Vector, y_pred: &Vector) -> Result<f64, LinalgError> {
    if y_true.is_empty() {
        return Err(LinalgError::EmptyInput);
    }

    // residual vector: r = y_true - y_pred
    let diff = y_true.sub(y_pred)?;
    // sum of squared residuals: r · r = sum(r_i * r_i) = sum(r_i^2)
    let sum_sq = diff.dot(&diff)?;

    // average over n observations
    Ok(sum_sq / (y_true.len() as f64))
}

/// Root Mean Squared Error: sqrt(MSE)
pub fn rmse(y_true: &Vector, y_pred: &Vector) -> Result<f64, LinalgError> {
    // square root of mse
    Ok(mse(y_true, y_pred)?.sqrt())
}

/// Coefficient of Determination (R^2)
///
/// Formula:
///   R^2 = 1 - (SS_res / SS_tot)
///
/// where:
///   SS_res = sum((y_true[i] - y_pred[i])^2)   -- unexplained variance (model's error)
///   SS_tot = sum((y_true[i] - mean(y_true))^2) -- total variance in the data
///
/// Interpretation:
///   - R^2 = 1.0 : model explains 100% of variance (perfect predictions)
///   - R^2 = 0.0 : model is no better than always predicting the mean of y_true
///   - R^2 < 0.0 : model performs worse than simply predicting the mean
pub fn r2_score(y_true: &Vector, y_pred: &Vector) -> Result<f64, LinalgError> {
    if y_true.is_empty() {
        return Err(LinalgError::EmptyInput);
    }

    let diff = y_true.sub(y_pred)?;
    // ss_res: sum of squared residuals between actual and predicted values
    let ss_res = diff.dot(&diff)?;

    // ss_tot: sum of squared deviations from the mean of y_true
    let mean = y_true.mean()?;
    let mean_vec = Vector::new(vec![mean; y_true.len()]);
    let total_diff = y_true.sub(&mean_vec)?;
    let ss_tot = total_diff.dot(&total_diff)?;

    // edge case: if all y_true values are identical, variance is 0 (avoid 0/0 = NaN)
    if ss_tot == 0.0 {
        return Ok(if ss_res == 0.0 { 1.0 } else { 0.0 });
    }

    Ok(1.0 - (ss_res / ss_tot))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mse_and_rmse() {
        let y_true = Vector::new(vec![3.0, -0.5, 2.0, 7.0]);
        let y_pred = Vector::new(vec![2.5, 0.0, 2.0, 8.0]);
        // diffs: [0.5, -0.5, 0.0, -1.0] -> squares: [0.25, 0.25, 0.0, 1.0] -> mean: 0.375
        let m = mse(&y_true, &y_pred).unwrap();
        assert!((m - 0.375).abs() < 1e-12);

        let r = rmse(&y_true, &y_pred).unwrap();
        assert!((r - 0.375_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn test_r2_perfect() {
        let y = Vector::new(vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(r2_score(&y, &y), Ok(1.0));
    }

    #[test]
    fn test_r2_known_value() {
        let y_true = Vector::new(vec![3.0, -0.5, 2.0, 7.0]);
        let y_pred = Vector::new(vec![2.5, 0.0, 2.0, 8.0]);
        // SS_res = 1.5, mean = 2.875, SS_tot = 29.1875 -> R^2 ≈ 0.9486081370
        let score = r2_score(&y_true, &y_pred).unwrap();
        assert!((score - 0.9486081370449679).abs() < 1e-9);
    }

    #[test]
    fn test_metrics_errors() {
        let empty = Vector::new(vec![]);
        assert_eq!(mse(&empty, &empty), Err(LinalgError::EmptyInput));

        let a = Vector::new(vec![1.0, 2.0]);
        let b = Vector::new(vec![1.0]);
        assert_eq!(
            mse(&a, &b),
            Err(LinalgError::DimensionMismatch {
                expected: 2,
                got: 1
            })
        );
    }
}