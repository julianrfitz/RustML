# RustML

A machine learning library in Rust, built from scratch as a learning project. Everything, including the linear algebra and random number generation, is written by hand with no external crates.

## Goals

- Learn Rust fundamentals (ownership, borrowing, traits, error handling, and testing) through applied machine learning.
- Implement core statistical and ML algorithms from the ground up.
- Verify numerical accuracy against standard references in R and Python.

## Roadmap

- [x] Core linear algebra utilities (vectors and matrices)
- [x] Evaluation metrics (MSE, RMSE, R²)
- [x] Linear Regression (batch gradient descent)
- [x] Runnable examples
- [x] CSV loading
- [x] Command-line model runner
- [x] Train/test split (seeded shuffle)
- [ ] Preprocessing (feature scaling)
- [ ] Logistic Regression
- [ ] Additional supervised and unsupervised algorithms

## Project Structure

```text
data/
├── clean.csv                 # 6 rows, exactly y = 3*x1 - 2*x2 + 5
├── noisy.csv                 # the same 6 points with noise added to y
└── big.csv                   # 200 rows, 2 features
examples/
└── linear_regression.rs      # using the library from code
reference/
└── linear_regression.R       # the same small datasets fitted with R's lm()
src/
├── lib.rs
├── main.rs                   # command-line runner
├── data.rs                   # load_csv, train_test_split, Split
├── rng.rs                    # Rng: seeded xorshift64 generator
├── metrics.rs                # mse, rmse, r2_score
├── linalg/
│   ├── mod.rs                # re-exports LinalgError, Vector, Matrix
│   ├── error.rs              # LinalgError (DimensionMismatch, ShapeMismatch, EmptyInput)
│   ├── vector.rs             # Vector: dot, add, sub, scale, sum, mean, l2_norm
│   └── matrix.rs             # Matrix: row-major storage, transpose, mat_vec_mul, mat_mul
└── models/
    ├── mod.rs
    └── linear_regression.rs  # LinearRegression: fit, predict, weights, bias
```

## Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (edition 2024)
- R (optional, only for the reference script)

### Build and Test

```bash
cargo build
cargo test
```

## Command-Line Usage

```text
cargo run -- <model> <csv_path> [options]
```

The only model so far is `linear_regression`.

| Option | Default | Description |
| --- | --- | --- |
| `--lr <f64>` | `0.05` | Learning rate |
| `--epochs <n>` | `5000` | Number of gradient descent steps |
| `--test-ratio <f64>` | no split | Fraction of rows held out for testing, e.g. `0.2` |
| `--seed <u64>` | `42` | Shuffle seed for the split |

Train on 80% of the rows and evaluate on the other 20%:

```bash
cargo run -- linear_regression data/big.csv --test-ratio 0.2 --seed 1 --lr 0.01
```

```text
Loaded 200 rows x 2 features from data/big.csv

--- linear_regression (lr=0.01, epochs=5000) ---
weights: [3.0308815958138835, -1.934695549292433]
bias:    4.550936
[train] n=160 MSE=0.985034 RMSE=0.992489 R^2=0.992050
[test] n=40 MSE=0.768163 RMSE=0.876449 R^2=0.994051
```

If training diverges, the runner reports an error. Lower `--lr` and try again. `big.csv` needs a smaller value than the default because its features are not scaled.

### CSV Format

- The first row must be a header.
- Every value must be numeric.
- The last column is the target `y`, and every column before it is a feature.

```text
x1,x2,y
1,1,6
2,1,9
```

## Library Usage

```rust
use rust_ml::data::{load_csv, train_test_split};
use rust_ml::metrics::{r2_score, rmse};
use rust_ml::models::LinearRegression;

fn main() {
    let (x, y) = load_csv("data/big.csv").unwrap();

    // Hold out 20% of the rows, shuffled with seed 1
    let split = train_test_split(&x, &y, 0.2, 1).unwrap();

    let mut model = LinearRegression::new(0.01, 5000);
    model.fit(&split.x_train, &split.y_train).unwrap();

    let preds = model.predict(&split.x_test).unwrap();
    println!("weights: {:?}", model.weights().as_slice());
    println!("bias:    {}", model.bias());
    println!("RMSE:    {}", rmse(&split.y_test, &preds).unwrap());
    println!("R²:      {}", r2_score(&split.y_test, &preds).unwrap());
}
```

For an example that builds its data in code, run:

```bash
cargo run --example linear_regression
```

## Checking Against R

`reference/linear_regression.R` fits the `clean.csv` and `noisy.csv` data with `lm()`. Compare its coefficients and metrics with the Rust output:

```bash
Rscript reference/linear_regression.R
cargo run -- linear_regression data/clean.csv
cargo run -- linear_regression data/noisy.csv
```

## Design Notes

- **Storage**: `Matrix` stores its data in a flat, row-major `Vec<f64>`. Element `(r, c)` lives at `data[r * cols + c]`.
- **Error handling**: Fallible linear algebra, metric, and model operations return `Result<T, LinalgError>` instead of panicking. The data functions and the command-line runner return `Result<T, String>` with readable messages, including line numbers for bad CSV rows.
- **Linear Regression**: Trained with batch gradient descent on the MSE loss.
  - Prediction: ŷ = Xw + b
  - Weight gradient: (2/n) · Xᵀ(ŷ − y)
  - Bias gradient: (2/n) · Σ(ŷ − y)
- **Train/test split**: Row indices are shuffled with Fisher-Yates, then divided into test and train sets. Each row stays paired with its target.
- **Randomness**: `Rng` is a small xorshift64 generator. The same seed always gives the same split. It is not suitable for cryptography.