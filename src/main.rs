use rust_ml::data::load_csv;
use rust_ml::linalg::{LinalgError, Matrix, Vector};
use rust_ml::metrics::{mse, r2_score, rmse};
use rust_ml::models::LinearRegression;
use std::str::FromStr;
use std::{env, process};

const USAGE: &str = "\
Usage: rust_ml <model> <csv_path> [options]

Models:
  linear_regression    options: --lr <f64> (default 0.05), --epochs <n> (default 5000)

Example:
  cargo run -- linear_regression data/noisy.csv --epochs 10000";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(msg) = run(&args) {
        eprintln!("error: {msg}\n\n{USAGE}");
        process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("expected a model name and a CSV path".to_string());
    }
    let model_name = args[0].as_str();
    let path = &args[1];
    let opts = &args[2..];

    let (x, y) = load_csv(path)?;
    println!("Loaded {} rows x {} features from {}", x.shape().0, x.shape().1, path);

    match model_name {
        "linear_regression" => run_linear_regression(&x, &y, opts),
        other => Err(format!("unknown model '{other}'")),
    }
}

fn run_linear_regression(x: &Matrix, y: &Vector, opts: &[String]) -> Result<(), String> {
    let lr: f64 = flag(opts, "--lr", 0.05)?;
    let epochs: usize = flag(opts, "--epochs", 5000)?;

    let mut model = LinearRegression::new(lr, epochs);
    model.fit(x, y).map_err(fmt_err)?;
    let preds = model.predict(x).map_err(fmt_err)?;

    println!("\n--- linear_regression (lr={lr}, epochs={epochs}) ---");
    println!("weights: {:?}", model.weights().as_slice());
    println!("bias:    {:.6}", model.bias());
    println!("MSE:     {:.6}", mse(y, &preds).map_err(fmt_err)?);
    println!("RMSE:    {:.6}", rmse(y, &preds).map_err(fmt_err)?);
    println!("R^2:     {:.6}", r2_score(y, &preds).map_err(fmt_err)?);
    Ok(())
}

/// Reads `--name value` from `opts`, or returns `default` if the flag is absent.
fn flag<T: FromStr>(opts: &[String], name: &str, default: T) -> Result<T, String> {
    match opts.iter().position(|a| a == name) {
        None => Ok(default),
        Some(i) => {
            let raw = opts.get(i + 1).ok_or(format!("{name} needs a value"))?;
            raw.parse::<T>()
                .map_err(|_| format!("invalid value '{raw}' for {name}"))
        }
    }
}

fn fmt_err(e: LinalgError) -> String {
    format!("{e:?}")
}