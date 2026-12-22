use crate::linalg::{Matrix, Vector};
use std::fs;
use crate::rng::Rng;

/// Loads a CSV (header row required). The last column is the target `y`;
/// every column before it is a feature.
pub fn load_csv(path: &str) -> Result<(Matrix, Vector), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read '{path}': {e}"))?;

    let mut features: Vec<f64> = Vec::new();
    let mut targets: Vec<f64> = Vec::new();
    let mut n_features = 0;

    for (i, line) in text.lines().enumerate().skip(1) {
        if line.trim().is_empty() {
            continue;
        }

        // Parse every cell; the first bad cell turns the whole result into Err.
        let vals = line
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("line {}: '{}' is not a number", i + 1, s.trim()))
            })
            .collect::<Result<Vec<f64>, String>>()?;

        if vals.len() < 2 {
            return Err(format!("line {}: need at least one feature and a target", i + 1));
        }

        let (x_part, y_part) = vals.split_at(vals.len() - 1);
        if targets.is_empty() {
            n_features = x_part.len();
        } else if x_part.len() != n_features {
            return Err(format!(
                "line {}: expected {} features, found {}",
                i + 1,
                n_features,
                x_part.len()
            ));
        }

        features.extend_from_slice(x_part);
        targets.push(y_part[0]);
    }

    if targets.is_empty() {
        return Err(format!("'{path}' has no data rows"));
    }

    let x = Matrix::new(targets.len(), n_features, features).map_err(|e| format!("{e:?}"))?;
    Ok((x, Vector::new(targets)))
}

pub struct Split {
    pub x_train: Matrix,
    pub x_test: Matrix,
    pub y_train: Vector,
    pub y_test: Vector,
}

/// Shuffles row indices (Fisher-Yates) with `seed`, then holds out
/// `test_ratio` of the rows as the test set.
pub fn train_test_split(
    x: &Matrix,
    y: &Vector,
    test_ratio: f64,
    seed: u64,
) -> Result<Split, String> {
    let n = x.rows;
    if n != y.len() {
        return Err(format!("x has {n} rows but y has {} values", y.len()));
    }
    if !(test_ratio > 0.0 && test_ratio < 1.0) {
        return Err(format!("test ratio must be between 0 and 1, got {test_ratio}"));
    }
    let n_test = (n as f64 * test_ratio).round() as usize;
    if n_test == 0 || n_test == n {
        return Err(format!("{n} rows is too few for test ratio {test_ratio}"));
    }

    let mut idx: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(seed);
    for i in (1..n).rev() {
        let j = rng.gen_range(i + 1);
        idx.swap(i, j);
    }

    let (test_idx, train_idx) = idx.split_at(n_test);
    let (x_train, y_train) = select_rows(x, y, train_idx)?;
    let (x_test, y_test) = select_rows(x, y, test_idx)?;
    Ok(Split { x_train, x_test, y_train, y_test })
}

/// Builds a new (Matrix, Vector) from the given row indices.
fn select_rows(x: &Matrix, y: &Vector, idx: &[usize]) -> Result<(Matrix, Vector), String> {
    let ys = y.as_slice();
    let mut data = Vec::with_capacity(idx.len() * x.cols);
    let mut targets = Vec::with_capacity(idx.len());
    for &i in idx {
        data.extend_from_slice(&x.data[i * x.cols..(i + 1) * x.cols]);
        targets.push(ys[i]);
    }
    let m = Matrix::new(idx.len(), x.cols, data).map_err(|e| format!("{e:?}"))?;
    Ok((m, Vector::new(targets)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_partitions_rows_without_overlap() {
        // Row i is [i, i*10] with target i, so rows can be tracked after shuffling.
        let data: Vec<f64> = (0..10).flat_map(|i| [i as f64, i as f64 * 10.0]).collect();
        let x = Matrix::new(10, 2, data).unwrap();
        let y = Vector::new((0..10).map(|i| i as f64).collect());

        let s = train_test_split(&x, &y, 0.3, 7).unwrap();
        assert_eq!(s.x_test.rows, 3);
        assert_eq!(s.x_train.rows, 7);

        // Each row stays paired with its own target.
        for (r, t) in s.y_train.as_slice().iter().enumerate() {
            assert_eq!(s.x_train.data[r * 2], *t);
        }

        let mut all: Vec<f64> = s.y_train.as_slice().to_vec();
        all.extend_from_slice(s.y_test.as_slice());
        all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(all, (0..10).map(|i| i as f64).collect::<Vec<_>>());
    }

    #[test]
    fn split_is_deterministic_for_a_seed() {
        let x = Matrix::new(6, 1, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let y = Vector::new(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let a = train_test_split(&x, &y, 0.5, 1).unwrap();
        let b = train_test_split(&x, &y, 0.5, 1).unwrap();
        assert_eq!(a.y_test, b.y_test);
    }
}