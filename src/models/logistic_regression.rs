use crate::linalg::{LinalgError, Matrix, Vector};

/// Numerically stable logistic function: 1 / (1 + e^-z).
/// Splitting on the sign of z avoids overflow in exp() for large |z|.
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

#[derive(Debug, Clone)]
pub struct LogisticRegression {
    weights: Vector,
    bias: f64,
    learning_rate: f64,
    epochs: usize,
}

impl LogisticRegression {
    pub fn new(learning_rate: f64, epochs: usize) -> LogisticRegression {
        LogisticRegression {
            weights: Vector::new(vec![]),
            bias: 0.0,
            learning_rate,
            epochs,
        }
    }

    pub fn weights(&self) -> &Vector {
        &self.weights
    }

    pub fn bias(&self) -> f64 {
        self.bias
    }

    /// P(y = 1 | x) for each row: sigmoid(X * w + b)
    pub fn predict_proba(&self, x: &Matrix) -> Result<Vector, LinalgError> {
        let xw = x.mat_vec_mul(&self.weights)?;
        let probs: Vec<f64> = xw
            .as_slice()
            .iter()
            .map(|z| sigmoid(z + self.bias))
            .collect();
        Ok(Vector::new(probs))
    }

    /// Hard 0.0 / 1.0 labels using a 0.5 threshold.
    pub fn predict(&self, x: &Matrix) -> Result<Vector, LinalgError> {
        let probs = self.predict_proba(x)?;
        let labels: Vec<f64> = probs
            .as_slice()
            .iter()
            .map(|&p| if p >= 0.5 { 1.0 } else { 0.0 })
            .collect();
        Ok(Vector::new(labels))
    }

    /// Batch gradient descent on binary cross-entropy. `y` must contain 0.0 / 1.0.
    pub fn fit(&mut self, x: &Matrix, y: &Vector) -> Result<(), LinalgError> {
        let (n_samples, n_features) = x.shape();
        if n_samples == 0 || n_features == 0 {
            return Err(LinalgError::EmptyInput);
        }
        if n_samples != y.len() {
            return Err(LinalgError::DimensionMismatch {
                expected: n_samples,
                got: y.len(),
            });
        }

        self.weights = Vector::zeros(n_features);
        self.bias = 0.0;

        let x_t = x.transpose();
        let n = n_samples as f64;

        for _ in 0..self.epochs {
            // p - y
            let error = self.predict_proba(x)?.sub(y)?;

            // dw = X^T (p - y) / n,  db = sum(p - y) / n
            let dw = x_t.mat_vec_mul(&error)?.scale(1.0 / n);
            let db = error.sum() / n;

            self.weights = self.weights.sub(&dw.scale(self.learning_rate))?;
            self.bias -= self.learning_rate * db;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::accuracy;

    #[test]
    fn test_sigmoid_values() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-12);
        assert!(sigmoid(1000.0) > 0.999999);
        assert!(sigmoid(-1000.0) < 1e-6);
        assert!(sigmoid(-1000.0).is_finite());
    }

    #[test]
    fn test_fit_separable_1d() {
        let x = Matrix::new(6, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let y = Vector::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);

        let mut model = LogisticRegression::new(0.1, 5000);
        model.fit(&x, &y).unwrap();

        let preds = model.predict(&x).unwrap();
        assert_eq!(accuracy(&y, &preds), Ok(1.0));

        let probs = model.predict_proba(&x).unwrap();
        assert!(probs.as_slice()[0] < 0.5);
        assert!(probs.as_slice()[5] > 0.5);
    }
}