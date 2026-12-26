# RustML

A machine learning library in Rust, built from scratch as a learning project. Everything, including the linear algebra and random number generation, is written by hand with no external crates.

## Goals

- Learn Rust fundamentals (ownership, borrowing, traits, error handling, and testing) through applied machine learning.
- Implement core statistical and ML algorithms from the ground up.
- Verify numerical accuracy against standard references in R and Python.

## Roadmap

- [x] Core linear algebra utilities (vectors and matrices)
- [x] Regression metrics (MSE, RMSE, R²)
- [x] Linear Regression (batch gradient descent)
- [x] Runnable examples
- [x] CSV loading
- [x] Command-line model runner
- [x] Train/test split (seeded shuffle)
- [x] Preprocessing (feature scaling)
- [x] Logistic Regression (binary, batch gradient descent)
- [x] Classification metrics (accuracy, precision, recall, F1, log loss)
- [x] R reference scripts for linear regression, logistic regression, and k-NN
- [x] k-Nearest Neighbors (classification and regression)
- [ ] Additional supervised and unsupervised algorithms (k-means, regularization, cross-validation, decision trees)

## Project Structure

```text
data/
├── clean.csv                  # 6 rows, exactly y = 3*x1 - 2*x2 + 5
├── noisy.csv                  # the same 6 points with noise added to y
├── big.csv                    # 200 rows, 2 features, numeric target
└── classify.csv               # 200 rows, 2 features, 0/1 label
examples/
└── linear_regression.rs       # using the library from code
reference/
├── linear_regression.R        # the small datasets fitted with R's lm()
├── logistic_regression.R      # classify.csv fitted with R's glm()
└── knn.R                      # classify.csv and big.csv checked with class::knn and brute force
src/
├── lib.rs
├── main.rs                    # command-line runner
├── data.rs                    # load_csv, train_test_split, Split
├── preprocessing.rs           # StandardScaler: fit, transform, fit_transform, means, stds
├── rng.rs                     # Rng: seeded xorshift64 generator
├── metrics.rs                 # mse, rmse, r2_score, accuracy, precision, recall, f1_score, log_loss
├── linalg/
│   ├── mod.rs                 # re-exports LinalgError, Vector, Matrix
│   ├── error.rs               # LinalgError (DimensionMismatch, ShapeMismatch, EmptyInput)
│   ├── vector.rs              # Vector: dot, add, sub, scale, sum, mean, l2_norm
│   └── matrix.rs              # Matrix: row-major storage, transpose, mat_vec_mul, mat_mul
└── models/
    ├── mod.rs
    ├── linear_regression.rs   # LinearRegression: fit, predict, weights, bias
    ├── logistic_regression.rs # LogisticRegression: fit, predict, predict_proba, weights, bias; sigmoid
    └── knn.rs                 # KNearestNeighbors: fit, predict (classification), predict_regression
```

## Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (edition 2024)
- R (optional, only for the reference scripts; `reference/knn.R` also needs the `class` package, which ships with R)

### Build and Test

```bash
cargo build
cargo test
```

## Command-Line Usage

```text
cargo run -- <model> <csv_path> [options]
```

| Model | Predicts | Metrics reported |
| --- | --- | --- |
| `linear_regression` | A number | MSE, RMSE, R² |
| `logistic_regression` | A 0 or 1 label | Accuracy, precision, recall, F1, log loss |
| `knn` | A 0 or 1 label | Accuracy, precision, recall, F1 |
| `knn_regression` | A number | MSE, RMSE, R² |

General options (all models):

| Option | Default | Description |
| --- | --- | --- |
| `--test-ratio <f64>` | no split | Fraction of rows held out for testing, e.g. `0.2` |
| `--seed <u64>` | `42` | Shuffle seed for the split |
| `--scale` | off | Standardize features, using training rows only to fit the scaler |

Model options:

| Option | Models | Default | Description |
| --- | --- | --- | --- |
| `--lr <f64>` | linear, logistic | `0.05` linear, `0.1` logistic | Learning rate |
| `--epochs <n>` | linear, logistic | `5000` | Number of gradient descent steps |
| `--k <n>` | knn, knn_regression | `5` | Number of neighbors |

### Linear Regression

Standardize the features, train on 80% of the rows, and evaluate on the other 20%:

```bash
cargo run -- linear_regression data/big.csv --test-ratio 0.2 --seed 1 --scale
```

```text
Loaded 200 rows x 2 features from data/big.csv

--- linear_regression (lr=0.05, epochs=5000) ---
weights: [8.705713726738608, -5.767333889018241]
bias:    10.866590
[train] n=160 MSE=0.985034 RMSE=0.992489 R^2=0.992050
[test] n=40 MSE=0.768165 RMSE=0.876450 R^2=0.994051
```

### Logistic Regression

The same steps on a dataset with 0/1 labels:

```bash
cargo run -- logistic_regression data/classify.csv --test-ratio 0.2 --seed 1 --scale
```

```text
Loaded 200 rows x 2 features from data/classify.csv

--- logistic_regression (lr=0.1, epochs=5000) ---
weights: [4.510745939743024, 5.285054338188519]
bias:    -0.109635
[train] n=160 accuracy=0.9688 precision=0.9634 recall=0.9753 f1=0.9693 log_loss=0.0722
[test] n=40 accuracy=0.9750 precision=1.0000 recall=0.9474 f1=0.9730 log_loss=0.0525
```

The default settings stop before the weights fully converge. To compare coefficients with an exact solver such as R's `glm()`, train for longer, e.g. `--scale --lr 1 --epochs 20000`, and give the solver features standardized the same way.

### k-Nearest Neighbors

`knn` classifies a 0/1 label by majority vote among the `k` closest training rows. `knn_regression` predicts a number by averaging the targets of the `k` closest training rows. Distances are Euclidean, so use `--scale` unless the features already share a scale.

```bash
cargo run -- knn data/classify.csv --scale --k 5
cargo run -- knn_regression data/big.csv --scale --k 5
```

```text
--- knn (k=5) ---
[train] n=200 accuracy=0.9750 precision=0.9703 recall=0.9800 f1=0.9751

--- knn_regression (k=5) ---
[train] n=200 MSE=1.361431 RMSE=1.166804 R^2=0.989113
```

Without `--test-ratio`, these scores are computed on the training rows, and each row counts as its own nearest neighbor, so they are optimistic. Add `--test-ratio 0.2` for an honest estimate. Use an odd `k` for classification, because a tie in the vote goes to label 0.

### Scaling and Divergence

With `--scale`, the weights and bias apply to the standardized features, so they differ from the coefficients in the original units.

If training diverges, the runner reports an error. Add `--scale` or lower `--lr` and try again. For example, `big.csv` diverges at the default learning rate without scaling, but trains with either `--scale` or `--lr 0.01`.

### CSV Format

- The first row must be a header.
- Every value must be numeric.
- The last column is the target, and every column before it is a feature.
- For `logistic_regression` and `knn`, the target must be exactly 0 or 1.

```text
x1,x2,y
1,1,6
2,1,9
```

## Library Usage

### Regression

```rust
use rust_ml::data::{load_csv, train_test_split};
use rust_ml::metrics::{r2_score, rmse};
use rust_ml::models::LinearRegression;
use rust_ml::preprocessing::StandardScaler;

fn main() {
    let (x, y) = load_csv("data/big.csv").unwrap();

    // Hold out 20% of the rows, shuffled with seed 1
    let split = train_test_split(&x, &y, 0.2, 1).unwrap();

    // Learn the means and standard deviations from the training rows only
    let (scaler, x_train) = StandardScaler::fit_transform(&split.x_train).unwrap();
    let x_test = scaler.transform(&split.x_test).unwrap();

    let mut model = LinearRegression::new(0.05, 5000);
    model.fit(&x_train, &split.y_train).unwrap();

    let preds = model.predict(&x_test).unwrap();
    println!("weights: {:?}", model.weights().as_slice());
    println!("bias:    {}", model.bias());
    println!("RMSE:    {}", rmse(&split.y_test, &preds).unwrap());
    println!("R²:      {}", r2_score(&split.y_test, &preds).unwrap());
}
```

For a linear regression example that builds its data in code, run:

```bash
cargo run --example linear_regression
```

### Classification

```rust
use rust_ml::data::{load_csv, train_test_split};
use rust_ml::metrics::{accuracy, f1_score, log_loss};
use rust_ml::models::LogisticRegression;
use rust_ml::preprocessing::StandardScaler;

fn main() {
    let (x, y) = load_csv("data/classify.csv").unwrap();
    let split = train_test_split(&x, &y, 0.2, 1).unwrap();

    let (scaler, x_train) = StandardScaler::fit_transform(&split.x_train).unwrap();
    let x_test = scaler.transform(&split.x_test).unwrap();

    let mut model = LogisticRegression::new(0.1, 5000);
    model.fit(&x_train, &split.y_train).unwrap();

    let labels = model.predict(&x_test).unwrap(); // 0.0 or 1.0
    let probs = model.predict_proba(&x_test).unwrap(); // P(y = 1)
    println!("accuracy: {}", accuracy(&split.y_test, &labels).unwrap());
    println!("F1:       {}", f1_score(&split.y_test, &labels).unwrap());
    println!("log loss: {}", log_loss(&split.y_test, &probs).unwrap());
}
```

When calling the library directly, make sure the labels are 0.0 or 1.0. The command-line runner checks this, but `fit` does not.

### k-Nearest Neighbors

```rust
use rust_ml::data::{load_csv, train_test_split};
use rust_ml::metrics::accuracy;
use rust_ml::models::KNearestNeighbors;
use rust_ml::preprocessing::StandardScaler;

fn main() {
    let (x, y) = load_csv("data/classify.csv").unwrap();
    let split = train_test_split(&x, &y, 0.2, 1).unwrap();

    let (scaler, x_train) = StandardScaler::fit_transform(&split.x_train).unwrap();
    let x_test = scaler.transform(&split.x_test).unwrap();

    let mut model = KNearestNeighbors::new(5);
    model.fit(&x_train, &split.y_train).unwrap();

    let labels = model.predict(&x_test).unwrap(); // majority vote, 0.0 or 1.0
    println!("accuracy: {}", accuracy(&split.y_test, &labels).unwrap());

    // For a numeric target, average the neighbors instead:
    // let preds = model.predict_regression(&x_test).unwrap();
}
```

## Checking Against R

Each script in `reference/` fits the same data with a standard R tool. Compare its output with the Rust output. Run all commands from the repository root.

### Linear regression

`reference/linear_regression.R` fits the `clean.csv` and `noisy.csv` data with `lm()`.

```bash
Rscript reference/linear_regression.R
cargo run -- linear_regression data/clean.csv
cargo run -- linear_regression data/noisy.csv
```

### Logistic regression

`reference/logistic_regression.R` fits `classify.csv` with `glm()` on all rows, using standardized features (population standard deviation, like `StandardScaler`). Train the Rust model long enough to converge, and compare the weights, bias, and metrics.

```bash
Rscript reference/logistic_regression.R
cargo run -- logistic_regression data/classify.csv --scale --lr 1 --epochs 20000
```

### k-Nearest Neighbors

`reference/knn.R` checks classification against `class::knn` on `classify.csv` and regression against a brute-force base R implementation on `big.csv`. Both use all rows, standardized features, and `k = 5`.

```bash
Rscript reference/knn.R
cargo run -- knn data/classify.csv --scale --k 5
cargo run -- knn_regression data/big.csv --scale --k 5
```

The reference scripts fit all rows with no train/test split, because R cannot reproduce the Rust shuffle. Do not pass `--test-ratio` when comparing.

## Design Notes

- **Storage**: `Matrix` stores its data in a flat, row-major `Vec<f64>`. Element `(r, c)` lives at `data[r * cols + c]`.
- **Error handling**: Fallible linear algebra, metric, preprocessing, and model operations return `Result<T, LinalgError>` instead of panicking. The data functions and the command-line runner return `Result<T, String>` with readable messages, including line numbers for bad CSV rows.
- **Linear Regression**: Trained with batch gradient descent on the MSE loss.
  - Prediction: ŷ = Xw + b
  - Weight gradient: (2/n) · Xᵀ(ŷ − y)
  - Bias gradient: (2/n) · Σ(ŷ − y)
- **Logistic Regression**: Trained with batch gradient descent on binary cross-entropy (log loss), with no regularization.
  - Probability: p = σ(Xw + b), where σ(z) = 1 / (1 + e⁻ᶻ)
  - Weight gradient: (1/n) · Xᵀ(p − y)
  - Bias gradient: (1/n) · Σ(p − y)
  - Label: 1 if p ≥ 0.5, otherwise 0
  - `sigmoid` uses a different but equivalent formula for negative z, so large values do not overflow.
- **k-Nearest Neighbors**: `fit` only stores the training data, and all the work happens in `predict`.
  - For each query row, the squared Euclidean distance to every training row is computed and the rows are sorted with `f64::total_cmp`. The sort is stable, so ties keep training order.
  - Classification takes the majority label among the `k` nearest rows, and a tie goes to 0. Regression takes their mean target.
  - If `k` is larger than the number of training rows, all rows are used.
  - Each prediction costs O(n log n) in the number of training rows.
- **Classification metrics**: Label 1 is the positive class. Precision, recall, and F1 return 0 when their denominator is 0. `log_loss` clamps probabilities to [1e-15, 1 − 1e-15] to avoid ln(0).
- **Train/test split**: Row indices are shuffled with Fisher-Yates, then divided into test and train sets. Each row stays paired with its target.
- **Feature scaling**: `StandardScaler` rescales each column with z = (x − mean) / std.
  - It uses the population standard deviation (divide by n). R's `scale()` divides by n − 1, so its values differ slightly.
  - The scaler is fitted on the training rows and then applied to the test rows, so no test data leaks into training.
  - A constant column becomes all zeros instead of NaN.
- **Randomness**: `Rng` is a small xorshift64 generator. The same seed always gives the same split. It is not suitable for cryptography.