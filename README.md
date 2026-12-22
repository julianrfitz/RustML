# RustML

A machine learning library in Rust, built from scratch as a learning project. Everything, including the linear algebra, is written by hand with no external ML or math crates.

## Goals

- Learn Rust fundamentals (ownership, borrowing, traits, error handling, and testing) through applied machine learning.
- Implement core statistical and ML algorithms from the ground up.
- Verify numerical accuracy against standard references in R and Python.

## Roadmap

- [x] Core linear algebra utilities (vectors and matrices)
- [x] Evaluation metrics (MSE, RMSE, R²)
- [x] Linear Regression (batch gradient descent)
- [ ] Runnable examples
- [ ] Preprocessing (feature scaling)
- [ ] Logistic Regression
- [ ] Additional supervised and unsupervised algorithms

## Project Structure

```text
src/
├── lib.rs
├── linalg/
│   ├── mod.rs        # re-exports LinalgError, Vector, Matrix
│   ├── error.rs      # LinalgError (DimensionMismatch, ShapeMismatch, EmptyInput)
│   ├── vector.rs     # Vector: dot, add, sub, scale, sum, mean, l2_norm
│   └── matrix.rs     # Matrix: row-major storage, transpose, mat_vec_mul, mat_mul
├── metrics.rs        # mse, rmse, r2_score
└── models/
    ├── mod.rs
    └── linear_regression.rs
```

## Design Notes

- **Storage**: `Matrix` stores its data in a flat, row-major `Vec<f64>`. Element `(r, c)` lives at `data[r * cols + c]`.
- **Error handling**: Fallible operations return `Result<T, LinalgError>` instead of panicking. Shape and dimension mismatches are reported as errors.
- **Linear Regression**: Trained with batch gradient descent on the MSE loss.
  - Prediction: ŷ = Xw + b
  - Weight gradient: (2/n) · Xᵀ(ŷ − y)
  - Bias gradient: (2/n) · Σ(ŷ − y)

## Usage

```rust
use rust_ml::linalg::{Matrix, Vector};
use rust_ml::metrics::{mse, r2_score};
use rust_ml::models::LinearRegression;

fn main() {
    // y = 2x + 1
    let x = Matrix::new(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let y = Vector::new(vec![3.0, 5.0, 7.0, 9.0]);

    let mut model = LinearRegression::new(0.05, 1000);
    model.fit(&x, &y).unwrap();

    let preds = model.predict(&x).unwrap();
    println!("weights: {:?}", model.weights());
    println!("bias:    {}", model.bias());
    println!("MSE:     {}", mse(&y, &preds).unwrap());
    println!("R²:      {}", r2_score(&y, &preds).unwrap());
}
```

## Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (edition 2024)

### Build and Test

```bash
cargo build
cargo test
```