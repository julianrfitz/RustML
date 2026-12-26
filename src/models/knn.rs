use crate::linalg::{LinalgError, Matrix, Vector};

/// k-nearest-neighbors model. `predict` does binary 0/1 classification by
/// majority vote; `predict_regression` averages the neighbors' targets.
#[derive(Debug, Clone)]
pub struct KNearestNeighbors {
    k: usize,
    x_train: Matrix,
    y_train: Vector,
}

impl KNearestNeighbors {
    pub fn new(k: usize) -> KNearestNeighbors {
        KNearestNeighbors {
            k,
            x_train: Matrix::zeros(0, 0),
            y_train: Vector::new(vec![]),
        }
    }

    pub fn fit(&mut self, x: &Matrix, y: &Vector) -> Result<(), LinalgError> {
        if self.k == 0 || x.rows == 0 || x.cols == 0 {
            return Err(LinalgError::EmptyInput);
        }
        if x.rows != y.len() {
            return Err(LinalgError::DimensionMismatch {
                expected: x.rows,
                got: y.len(),
            });
        }
        self.x_train = x.clone();
        self.y_train = y.clone();
        Ok(())
    }

    /// Classification: majority vote among the k nearest neighbors (0.0 / 1.0).
    pub fn predict(&self, x: &Matrix) -> Result<Vector, LinalgError> {
        self.check_query(x)?;
        let preds: Vec<f64> = (0..x.rows)
            .map(|r| majority_vote(&self.nearest_labels(row(x, r))))
            .collect();
        Ok(Vector::new(preds))
    }

    /// Regression: mean target of the k nearest neighbors.
    pub fn predict_regression(&self, x: &Matrix) -> Result<Vector, LinalgError> {
        self.check_query(x)?;
        let preds: Vec<f64> = (0..x.rows)
            .map(|r| {
                let neighbors = self.nearest_labels(row(x, r));
                neighbors.iter().sum::<f64>() / neighbors.len() as f64
            })
            .collect();
        Ok(Vector::new(preds))
    }

    fn check_query(&self, x: &Matrix) -> Result<(), LinalgError> {
        if self.x_train.rows == 0 {
            return Err(LinalgError::EmptyInput);
        }
        if x.cols != self.x_train.cols {
            return Err(LinalgError::DimensionMismatch {
                expected: self.x_train.cols,
                got: x.cols,
            });
        }
        Ok(())
    }

    /// Targets of the k training rows closest to `query`, nearest first.
    fn nearest_labels(&self, query: &[f64]) -> Vec<f64> {
        let labels = self.y_train.as_slice();
        let mut dists: Vec<(f64, f64)> = (0..self.x_train.rows)
            .map(|r| (squared_distance(row(&self.x_train, r), query), labels[r]))
            .collect();
        dists.sort_by(|a, b| a.0.total_cmp(&b.0));
        dists.iter().take(self.k).map(|&(_, label)| label).collect()
    }
}

fn row(m: &Matrix, r: usize) -> &[f64] {
    &m.data[r * m.cols..(r + 1) * m.cols]
}

fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| (p - q).powi(2)).sum()
}

/// 1.0 if more than half the neighbors are 1.0, else 0.0 (ties go to 0.0).
fn majority_vote(labels: &[f64]) -> f64 {
    let ones = labels.iter().filter(|&&l| l == 1.0).count();
    if ones * 2 > labels.len() { 1.0 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> (Matrix, Vector) {
        let x = Matrix::new(6, 1, vec![1.0, 2.0, 3.0, 10.0, 11.0, 12.0]).unwrap();
        let y = Vector::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        (x, y)
    }

    #[test]
    fn test_predict_two_clusters() {
        let (x, y) = toy();
        let mut model = KNearestNeighbors::new(3);
        model.fit(&x, &y).unwrap();
        let q = Matrix::new(2, 1, vec![2.5, 10.5]).unwrap();
        assert_eq!(model.predict(&q), Ok(Vector::new(vec![0.0, 1.0])));
    }

    #[test]
    fn test_k_equals_one_is_nearest_point() {
        let (x, y) = toy();
        let mut model = KNearestNeighbors::new(1);
        model.fit(&x, &y).unwrap();
        let q = Matrix::new(1, 1, vec![6.4]).unwrap();
        assert_eq!(model.predict(&q), Ok(Vector::new(vec![0.0])));
    }

    #[test]
    fn test_regression_averages_neighbors() {
        // y = 10 * x, so the 2 nearest to 2.4 are x=2 and x=3 -> mean 25
        let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let y = Vector::new(vec![10.0, 20.0, 30.0, 40.0]);
        let mut model = KNearestNeighbors::new(2);
        model.fit(&x, &y).unwrap();
        let q = Matrix::new(1, 1, vec![2.4]).unwrap();
        assert_eq!(model.predict_regression(&q), Ok(Vector::new(vec![25.0])));
    }

    #[test]
    fn test_k_larger_than_n_uses_all_rows() {
        let x = Matrix::new(2, 1, vec![1.0, 2.0]).unwrap();
        let y = Vector::new(vec![10.0, 20.0]);
        let mut model = KNearestNeighbors::new(50);
        model.fit(&x, &y).unwrap();
        let q = Matrix::new(1, 1, vec![1.0]).unwrap();
        assert_eq!(model.predict_regression(&q), Ok(Vector::new(vec![15.0])));
    }

    #[test]
    fn test_errors() {
        let (x, y) = toy();
        assert_eq!(KNearestNeighbors::new(0).fit(&x, &y), Err(LinalgError::EmptyInput));

        let mut model = KNearestNeighbors::new(3);
        model.fit(&x, &y).unwrap();
        let bad = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
        assert_eq!(
            model.predict(&bad),
            Err(LinalgError::DimensionMismatch { expected: 1, got: 2 })
        );
    }
}