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

/// Returns (true positives, false positives, false negatives, true negatives).
fn confusion_counts(
    y_true: &Vector,
    y_pred: &Vector,
) -> Result<(f64, f64, f64, f64), LinalgError> {
    if y_true.is_empty() {
        return Err(LinalgError::EmptyInput);
    }
    if y_true.len() != y_pred.len() {
        return Err(LinalgError::DimensionMismatch {
            expected: y_true.len(),
            got: y_pred.len(),
        });
    }

    let (mut tp, mut fp, mut fneg, mut tn) = (0.0, 0.0, 0.0, 0.0);
    for (t, p) in y_true.as_slice().iter().zip(y_pred.as_slice()) {
        match (*t >= 0.5, *p >= 0.5) {
            (true, true) => tp += 1.0,
            (false, true) => fp += 1.0,
            (true, false) => fneg += 1.0,
            (false, false) => tn += 1.0,
        }
    }
    Ok((tp, fp, fneg, tn))
}

/// Fraction of predictions that are correct: (TP + TN) / n
pub fn accuracy(y_true: &Vector, y_pred: &Vector) -> Result<f64, LinalgError> {
    let (tp, fp, fneg, tn) = confusion_counts(y_true, y_pred)?;
    Ok((tp + tn) / (tp + fp + fneg + tn))
}

/// Of everything predicted positive, how much was truly positive: TP / (TP + FP).
/// Returns 0.0 when nothing was predicted positive.
pub fn precision(y_true: &Vector, y_pred: &Vector) -> Result<f64, LinalgError> {
    let (tp, fp, _, _) = confusion_counts(y_true, y_pred)?;
    let denom = tp + fp;
    Ok(if denom == 0.0 { 0.0 } else { tp / denom })
}

/// Of everything truly positive, how much was found: TP / (TP + FN).
/// Returns 0.0 when there are no positives.
pub fn recall(y_true: &Vector, y_pred: &Vector) -> Result<f64, LinalgError> {
    let (tp, _, fneg, _) = confusion_counts(y_true, y_pred)?;
    let denom = tp + fneg;
    Ok(if denom == 0.0 { 0.0 } else { tp / denom })
}

/// Harmonic mean of precision and recall.
pub fn f1_score(y_true: &Vector, y_pred: &Vector) -> Result<f64, LinalgError> {
    let p = precision(y_true, y_pred)?;
    let r = recall(y_true, y_pred)?;
    Ok(if p + r == 0.0 { 0.0 } else { 2.0 * p * r / (p + r) })
}

/// Binary cross-entropy: -mean(y*ln(p) + (1-y)*ln(1-p)).
/// Probabilities are clamped to [1e-15, 1 - 1e-15] so ln(0) can't produce infinity.
pub fn log_loss(y_true: &Vector, y_prob: &Vector) -> Result<f64, LinalgError> {
    if y_true.is_empty() {
        return Err(LinalgError::EmptyInput);
    }
    if y_true.len() != y_prob.len() {
        return Err(LinalgError::DimensionMismatch {
            expected: y_true.len(),
            got: y_prob.len(),
        });
    }
    let eps = 1e-15;
    let total: f64 = y_true
        .as_slice()
        .iter()
        .zip(y_prob.as_slice())
        .map(|(t, p)| {
            let p = p.clamp(eps, 1.0 - eps);
            -(t * p.ln() + (1.0 - t) * (1.0 - p).ln())
        })
        .sum();
    Ok(total / y_true.len() as f64)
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

    #[test]
    fn test_classification_metrics() {
        // TP=2, FP=1, FN=1, TN=2
        let y_true = Vector::new(vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
        let y_pred = Vector::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
        assert!((accuracy(&y_true, &y_pred).unwrap() - 4.0 / 6.0).abs() < 1e-12);
        assert!((precision(&y_true, &y_pred).unwrap() - 2.0 / 3.0).abs() < 1e-12);
        assert!((recall(&y_true, &y_pred).unwrap() - 2.0 / 3.0).abs() < 1e-12);
        assert!((f1_score(&y_true, &y_pred).unwrap() - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_precision_zero_when_no_positive_predictions() {
        let y_true = Vector::new(vec![1.0, 0.0]);
        let y_pred = Vector::new(vec![0.0, 0.0]);
        assert_eq!(precision(&y_true, &y_pred), Ok(0.0));
        assert_eq!(f1_score(&y_true, &y_pred), Ok(0.0));
    }

    #[test]
    fn test_log_loss_known_value() {
        let y_true = Vector::new(vec![1.0, 0.0]);
        let y_prob = Vector::new(vec![0.9, 0.2]);
        let expected = -((0.9_f64).ln() + (0.8_f64).ln()) / 2.0;
        assert!((log_loss(&y_true, &y_prob).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn test_log_loss_survives_extreme_probabilities() {
        let y_true = Vector::new(vec![1.0]);
        let y_prob = Vector::new(vec![0.0]);
        assert!(log_loss(&y_true, &y_prob).unwrap().is_finite());
    }
}