use rust_ml::linalg::{Matrix, Vector};
use rust_ml::metrics::{mse, r2_score, rmse};
use rust_ml::models::LinearRegression;

/// Data generated from y = 3*x1 - 2*x2 + 5 (6 samples x 2 features).
fn training_data() -> (Matrix, Vector) {
    let x = Matrix::new(
        6,
        2,
        vec![
            1.0, 1.0, //  6
            2.0, 1.0, //  9
            1.0, 3.0, //  2
            3.0, 2.0, // 10
            4.0, 3.0, // 11
            5.0, 1.0, // 18
        ],
    )
        .unwrap();
    let y = Vector::new(vec![6.0, 9.0, 2.0, 10.0, 11.0, 18.0]);
    (x, y)
}

fn main() {
    let (x, y) = training_data();

    let mut model = LinearRegression::new(0.05, 5000);
    model.fit(&x, &y).expect("training failed");

    println!("--- Learned parameters ---");
    println!("weights: {:?}", model.weights().as_slice());
    println!("bias:    {:.4}", model.bias());

    let preds = model.predict(&x).expect("prediction failed");
    println!("\n--- Training metrics ---");
    println!("MSE:  {:.6}", mse(&y, &preds).unwrap());
    println!("RMSE: {:.6}", rmse(&y, &preds).unwrap());
    println!("R^2:  {:.6}", r2_score(&y, &preds).unwrap());

    let new_x = Matrix::new(1, 2, vec![4.0, 1.0]).unwrap();
    let new_pred = model.predict(&new_x).unwrap();
    println!("\n--- Unseen data ---");
    println!("prediction for (4, 1): {:.4} (expected ~15)", new_pred.as_slice()[0]);
}