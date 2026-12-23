use crate::linalg::{LinalgError, Matrix};

/// Rescales each column to mean 0 and standard deviation 1
/// Fit on training data only, then apply to both train and test
#[derive(Debug, Clone)]
pub struct StandardScaler {
    means: Vec<f64>,
    stds: Vec<f64>,
}

impl StandardScaler {
    pub fn fit(x: &Matrix) -> Result<Self, LinalgError> {
        if x.rows == 0 {
            return Err(LinalgError::EmptyInput);
        }
        let n = x.rows as f64;
        let mut means = vec![0.0; x.cols];
        let mut stds = vec![0.0; x.cols];

        for r in 0..x.rows {
            for c in 0..x.cols {
                means[c] += x.data[r * x.cols + c];
            }
        }
        for m in means.iter_mut() {
            *m /= n;
        }

        for r in 0..x.rows {
            for c in 0..x.cols {
                let d = x.data[r * x.cols + c] - means[c];
                stds[c] += d * d;
            }
        }
        for s in stds.iter_mut() {
            *s = (*s / n).sqrt();
            // A constant column has std 0; use 1 so it maps to all zeros and not NaN.
            if *s < 1e-12 {
                *s = 1.0;
            }
        }

        Ok(Self { means, stds })
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix, LinalgError> {
        if x.cols != self.means.len() {
            return Err(LinalgError::DimensionMismatch {
                expected: self.means.len(),
                got: x.cols,
            });
        }
        let mut data = Vec::with_capacity(x.data.len());
        for r in 0..x.rows {
            for c in 0..x.cols {
                data.push((x.data[r * x.cols + c] - self.means[c]) / self.stds[c]);
            }
        }
        Matrix::new(x.rows, x.cols, data)
    }

    pub fn fit_transform(x: &Matrix) -> Result<(Self, Matrix), LinalgError> {
        let scaler = Self::fit(x)?;
        let scaled = scaler.transform(x)?;
        Ok((scaler, scaled))
    }

    pub fn means(&self) -> &[f64] {
        &self.means
    }

    pub fn stds(&self) -> &[f64] {
        &self.stds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn fit_computes_means_and_population_stds() {
        // col0 = [1,2,3], col1 = [10,10,10] (constant)
        let x = Matrix::new(3, 2, vec![1.0, 10.0, 2.0, 10.0, 3.0, 10.0]).unwrap();
        let s = StandardScaler::fit(&x).unwrap();
        assert!(close(s.means()[0], 2.0) && close(s.means()[1], 10.0));
        assert!(close(s.stds()[0], (2.0_f64 / 3.0).sqrt()));
        assert_eq!(s.stds()[1], 1.0); // constant column fallback
    }

    #[test]
    fn transform_gives_zero_mean_unit_variance() {
        let x = Matrix::new(4, 1, vec![2.0, 4.0, 6.0, 8.0]).unwrap();
        let (_, z) = StandardScaler::fit_transform(&x).unwrap();
        let mean: f64 = z.data.iter().sum::<f64>() / 4.0;
        let var: f64 = z.data.iter().map(|v| v * v).sum::<f64>() / 4.0;
        assert!(close(mean, 0.0));
        assert!(close(var, 1.0));
    }

    #[test]
    fn constant_column_becomes_zeros() {
        let x = Matrix::new(3, 2, vec![1.0, 10.0, 2.0, 10.0, 3.0, 10.0]).unwrap();
        let (_, z) = StandardScaler::fit_transform(&x).unwrap();
        for r in 0..3 {
            assert_eq!(z.data[r * 2 + 1], 0.0);
        }
    }

    #[test]
    fn transform_rejects_wrong_column_count() {
        let x = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let s = StandardScaler::fit(&x).unwrap();
        let bad = Matrix::new(2, 3, vec![0.0; 6]).unwrap();
        assert_eq!(
            s.transform(&bad),
            Err(LinalgError::DimensionMismatch { expected: 2, got: 3 })
        );
    }
}