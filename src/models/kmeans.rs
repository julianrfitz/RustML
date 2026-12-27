use super::util::{row, squared_distance};
use crate::linalg::{LinalgError, Matrix, Vector};
use crate::rng::Rng;

/// k means clustering
#[derive(Debug, Clone)]
pub struct KMeans {
    k: usize,
    max_iters: usize,
    seed: u64,
    n_init: usize,
    centroids: Matrix,
    iterations: usize,
}

impl KMeans {
    /// make a new empty KMeans object
    pub fn new(k: usize, max_iters: usize, seed: u64) -> Self {
        Self{
            k,
            max_iters,
            seed,
            n_init: 1,
            centroids: Matrix::zeros(0, 0),
            iterations: 0,
        }
    }

    /// `k x n_features` matrix, one centroid per row.
    pub fn centroids(&self) -> &Matrix {
        &self.centroids
    }

    /// Number of assignment passes the last `fit` ran.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Run the algorithm `n_init` times from different starting rows and keep
    /// the run with the lowest inertia.
    pub fn with_n_init(mut self, n_init: usize) -> KMeans {
        self.n_init = n_init.max(1);
        self
    }

    pub fn fit(&mut self, x: &Matrix) -> Result<(), LinalgError> {
        if self.k == 0 || x.rows == 0 || x.cols == 0 {
            return Err(LinalgError::EmptyInput);
        }
        if self.k > x.rows {
            return Err(LinalgError::DimensionMismatch {
                expected: self.k,
                got: x.rows,
            });
        }

        let mut rng = Rng::new(self.seed);
        let mut best: Option<(Matrix, usize, f64)> = None;

        for _ in 0..self.n_init {
            let (centroids, iterations) = self.run_once(x, &mut rng);
            let inertia: f64 = (0..x.rows)
                .map(|r| nearest_centroid(&centroids, row(x, r)).1)
                .sum();
            let better = match &best {
                None => true,
                Some((_, _, best_inertia)) => inertia < *best_inertia,
            };
            if better {
                best = Some((centroids, iterations, inertia));
            }
        }

        let (centroids, iterations, _) = best.expect("n_init is at least 1");
        self.centroids = centroids;
        self.iterations = iterations;
        Ok(())
    }

    /// One full run of Lloyd's algorithm from random starting rows.
    fn run_once(&self, x: &Matrix, rng: &mut Rng) -> (Matrix, usize) {
        let (n, d) = x.shape();

        let mut idx: Vec<usize> = (0..n).collect();
        for i in 0..self.k {
            let j = i + rng.gen_range(n - i);
            idx.swap(i, j);
        }
        let mut centroids = Matrix::zeros(self.k, d);
        for (c, &r) in idx[..self.k].iter().enumerate() {
            centroids.data[c * d..(c + 1) * d].copy_from_slice(row(x, r));
        }

        let mut assignments = vec![usize::MAX; n];
        let mut iterations = 0;

        for _ in 0..self.max_iters {
            iterations += 1;

            let mut changed = false;
            for r in 0..n {
                let (c, _) = nearest_centroid(&centroids, row(x, r));
                if assignments[r] != c {
                    assignments[r] = c;
                    changed = true;
                }
            }
            if !changed {
                break;
            }

            let mut sums = vec![0.0; self.k * d];
            let mut counts = vec![0usize; self.k];
            for r in 0..n {
                let c = assignments[r];
                counts[c] += 1;
                for (j, v) in row(x, r).iter().enumerate() {
                    sums[c * d + j] += v;
                }
            }
            for c in 0..self.k {
                if counts[c] > 0 {
                    for j in 0..d {
                        centroids.data[c * d + j] = sums[c * d + j] / counts[c] as f64;
                    }
                }
            }
        }

        (centroids, iterations)
    }

    /// Cluster index (0.0, 1.0, ...) of the nearest centroid for each row.
    pub fn predict(&self, x: &Matrix) -> Result<Vector, LinalgError> {
        self.check_query(x)?;
        let ids: Vec<f64> = (0..x.rows)
            .map(|r| nearest_centroid(&self.centroids, row(x, r)).0 as f64)
            .collect();
        Ok(Vector::new(ids))
    }

    /// Sum of squared distances from each row to its nearest centroid.
    pub fn inertia(&self, x: &Matrix) -> Result<f64, LinalgError> {
        self.check_query(x)?;
        Ok((0..x.rows)
            .map(|r| nearest_centroid(&self.centroids, row(x, r)).1)
            .sum())
    }

    fn check_query(&self, x: &Matrix) -> Result<(), LinalgError> {
        if self.centroids.rows == 0 {
            return Err(LinalgError::EmptyInput);
        }
        if x.cols != self.centroids.cols {
            return Err(LinalgError::DimensionMismatch {
                expected: self.centroids.cols,
                got: x.cols,
            });
        }
        Ok(())
    }
}

/// (index, squared distance) of the centroid closest to `point`.
/// Ties go to the lower index.
fn nearest_centroid(centroids: &Matrix, point: &[f64]) -> (usize, f64) {
    let mut best = 0;
    let mut best_d = f64::INFINITY;
    for c in 0..centroids.rows {
        let d = squared_distance(row(centroids, c), point);
        if d < best_d {
            best = c;
            best_d = d;
        }
    }
    (best, best_d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_clusters() -> Matrix {
        Matrix::new(6, 1, vec![1.0, 2.0, 3.0, 10.0, 11.0, 12.0]).unwrap()
    }

    #[test]
    fn test_finds_two_clusters() {
        let x = two_clusters();
        let mut model = KMeans::new(2, 100, 7);
        model.fit(&x).unwrap();

        let labels = model.predict(&x).unwrap();
        let l = labels.as_slice();
        assert_eq!(l[0], l[1]);
        assert_eq!(l[1], l[2]);
        assert_eq!(l[3], l[4]);
        assert_eq!(l[4], l[5]);
        assert_ne!(l[0], l[3]);

        let mut c = vec![model.centroids().data[0], model.centroids().data[1]];
        c.sort_by(|a, b| a.total_cmp(b));
        assert!((c[0] - 2.0).abs() < 1e-12);
        assert!((c[1] - 11.0).abs() < 1e-12);

        // (1,2,3 around 2) + (10,11,12 around 11) = 2 + 2
        assert!((model.inertia(&x).unwrap() - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_k_equals_one_is_the_mean() {
        let x = two_clusters();
        let mut model = KMeans::new(1, 100, 1);
        model.fit(&x).unwrap();
        assert!((model.centroids().data[0] - 6.5).abs() < 1e-12);
    }

    #[test]
    fn test_same_seed_same_result() {
        let x = two_clusters();
        let mut a = KMeans::new(2, 100, 42);
        let mut b = KMeans::new(2, 100, 42);
        a.fit(&x).unwrap();
        b.fit(&x).unwrap();
        assert_eq!(a.centroids(), b.centroids());
    }

    #[test]
    fn test_errors() {
        let x = two_clusters();
        assert_eq!(KMeans::new(0, 10, 1).fit(&x), Err(LinalgError::EmptyInput));
        assert_eq!(
            KMeans::new(7, 10, 1).fit(&x),
            Err(LinalgError::DimensionMismatch { expected: 7, got: 6 })
        );
        // predict before fit
        assert_eq!(KMeans::new(2, 10, 1).predict(&x), Err(LinalgError::EmptyInput));

        let mut model = KMeans::new(2, 10, 1);
        model.fit(&x).unwrap();
        let bad = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
        assert_eq!(
            model.predict(&bad),
            Err(LinalgError::DimensionMismatch { expected: 1, got: 2 })
        );
    }

    #[test]
    fn test_n_init_never_worse_than_single_run() {
        let x = two_clusters();
        let mut single = KMeans::new(2, 100, 3);
        single.fit(&x).unwrap();
        let mut multi = KMeans::new(2, 100, 3).with_n_init(10);
        multi.fit(&x).unwrap();
        assert!(multi.inertia(&x).unwrap() <= single.inertia(&x).unwrap() + 1e-12);
    }
}