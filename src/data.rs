use crate::linalg::{Matrix, Vector};
use std::fs;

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