use crate::linalg::{ LinalgError, Vector, Matrix};

#[derive(Debug, Clone)]
pub struct LinearRegression {
    weights: Vector,
    bias: f64,
    learning_rate: f64,
    epochs: usize,
}

impl LinearRegression {
    /// creates a linear regression model with the given parameters
    pub fn new(learning_rate: f64, epochs: usize) -> LinearRegression {
        LinearRegression {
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

    /// Predicts target values for feature matrix `x` (shape: n_samples x n_features).
    ///
    /// Formula: y_hat = X * w + b
    pub fn predict(&self, x: &Matrix) -> Result<Vector, LinalgError> {
        let xw = x.mat_vec_mul(&self.weights)?;
        let bias_vec = Vector::new(vec![self.bias; xw.len()]);
        xw.add(&bias_vec)
    }

    /// fit the model to the training data `(x, y)` using batch gradient descent
    pub fn fit(&mut self, x: &Matrix, y: &Vector) -> Result<(), LinalgError> {
        let (n_samples, n_features) = x.shape();
        if n_samples == 0 || n_features == 0 {
            return Err(LinalgError::EmptyInput);
        }
        if n_samples != y.len() {
            return Err(LinalgError::DimensionMismatch{
                expected: n_samples,
                got: y.len(),
            });
        }

        // Start weights and bias at zero
        self.weights = Vector::zeros(n_features);
        self.bias = 0.0;

        // Precompute X^T once outside the loop
        let x_t = x.transpose();
        let n = n_samples as f64;

        // repeat this loop self.epochs times, and ignore the loop counter.
        for _ in 0..self.epochs {
            // 1. Forward pass: y_pred = X * w + b
            let y_pred = self.predict(x)?;

            // 2. Error vector: e = y_pred - y
            let error = y_pred.sub(y)?;

            // 3. Gradients of MSE with respect to w and b:
            //    dw = (2 / n) * X^T * (y_pred - y)
            //    db = (2 / n) * sum(y_pred - y)
            let dw = x_t.mat_vec_mul(&error)?.scale(2.0 / n);
            let db = (2.0 / n) * error.sum();

            // 4. Gradient descent step: move downhill
            self.weights = self.weights.sub(&dw.scale(self.learning_rate))?;
            self.bias -= self.learning_rate * db;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::r2_score;

    #[test]
    fn test_fit_1d_line() {
        // True relationship: y = 2x + 1
        let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Vector::new(vec![3.0, 5.0, 7.0, 9.0]);

        let mut model = LinearRegression::new(0.05, 1000);
        model.fit(&x, &y).unwrap();

        let preds = model.predict(&x).unwrap();
        let r2 = r2_score(&y, &preds).unwrap();

        assert!((model.weights().as_slice()[0] - 2.0).abs() < 1e-3);
        assert!((model.bias() - 1.0).abs() < 1e-3);
        assert!(r2 > 0.9999);
    }

    #[test]
    fn test_fit_2d_plane() {
        // True relationship: y = 3*x1 - 2*x2 + 5
        let x = Matrix::new(
            4,
            2,
            vec![
                1.0, 1.0, // y = 6
                2.0, 1.0, // y = 9
                1.0, 3.0, // y = 2
                3.0, 2.0, // y = 10
            ],
        )
            .unwrap();
        let y = Vector::new(vec![6.0, 9.0, 2.0, 10.0]);

        let mut model = LinearRegression::new(0.05, 2000);
        model.fit(&x, &y).unwrap();

        let w = model.weights().as_slice();
        assert!((w[0] - 3.0).abs() < 1e-2);
        assert!((w[1] - (-2.0)).abs() < 1e-2);
        assert!((model.bias() - 5.0).abs() < 1e-2);
    }
}