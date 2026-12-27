//! Small helpers shared by the distance-based models (k-NN, k-means).
use crate::linalg::Matrix;

/// Row `r` of `m` as a borrowed slice. No copying.
pub(crate) fn row(m: &Matrix, r: usize) -> &[f64] {
    &m.data[r * m.cols..(r + 1) * m.cols]
}

/// Squared Euclidean distance. Skipping the sqrt doesn't change the ordering.
pub(crate) fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| (p - q).powi(2)).sum()
}