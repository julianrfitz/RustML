use rust_ml::data::{load_csv, train_test_split};
use rust_ml::linalg::{LinalgError, Matrix, Vector};
use rust_ml::metrics::{
    accuracy, f1_score, log_loss, mse, precision, r2_score, recall, rmse,
};
use rust_ml::models::{KMeans, KNearestNeighbors, LinearRegression, LogisticRegression};
use rust_ml::preprocessing::StandardScaler;
use std::collections::HashMap;
use std::str::FromStr;
use std::{env, process};

const USAGE: &str = "\
Usage: rust_ml <model> <csv_path> [options]

Models:
  linear_regression      options: --lr <f64> (default 0.05), --epochs <n> (default 5000)
  logistic_regression    options: --lr <f64> (default 0.1),  --epochs <n> (default 5000)
                         labels (last CSV column) must be exactly 0 or 1
  knn                    options: --k <n> (default 5)
                         labels (last CSV column) must be exactly 0 or 1
  knn_regression         options: --k <n> (default 5)
  kmeans                 options: --k <n> (default 3), --max-iters <n> (default 300)
                         --n-init <n> (default 10): restarts, keeps the lowest inertia
                         the last CSV column is not used for fitting, only to report purity

General options:
  --test-ratio <f64>   fraction of rows held out for testing, e.g. 0.2 (default: no split)
  --seed <u64>         shuffle seed for the split, and the k-means start (default 42)
  --scale              standardize features (fit on training rows only)

Examples:
  cargo run -- linear_regression data/big.csv --test-ratio 0.2 --seed 1 --scale
  cargo run -- logistic_regression data/classify.csv --test-ratio 0.2 --seed 1 --scale
  cargo run -- knn data/classify.csv --test-ratio 0.2 --seed 1 --scale
  cargo run -- knn_regression data/big.csv --test-ratio 0.2 --seed 1 --scale
  cargo run -- kmeans data/classify.csv --k 2 --scale";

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

    let test_ratio: f64 = flag(opts, "--test-ratio", 0.0)?;
    let seed: u64 = flag(opts, "--seed", 42)?;

    // `test` is Some((x_test, y_test)) only when a split was requested.
    let (x_train, y_train, test) = if test_ratio > 0.0 {
        let s = train_test_split(&x, &y, test_ratio, seed)?;
        (s.x_train, s.y_train, Some((s.x_test, s.y_test)))
    } else {
        (x, y, None)
    };

    // Fit the scaler on training rows only, then apply it to the test rows too.
    let (x_train, test) = if has_flag(opts, "--scale") {
        let (scaler, x_scaled) = StandardScaler::fit_transform(&x_train).map_err(fmt_err)?;
        let test = match test {
            Some((x_te, y_te)) => Some((scaler.transform(&x_te).map_err(fmt_err)?, y_te)),
            None => None,
        };
        (x_scaled, test)
    } else {
        (x_train, test)
    };

    match model_name {
        "linear_regression" => run_linear_regression(&x_train, &y_train, test.as_ref(), opts),
        "logistic_regression" => run_logistic_regression(&x_train, &y_train, test.as_ref(), opts),
        "knn" => run_knn(&x_train, &y_train, test.as_ref(), opts, false),
        "knn_regression" => run_knn(&x_train, &y_train, test.as_ref(), opts, true),
        "kmeans" => run_kmeans(&x_train, &y_train, test.as_ref(), opts, seed),
        other => Err(format!("unknown model '{other}'")),
    }
}

fn run_linear_regression(
    x: &Matrix,
    y: &Vector,
    test: Option<&(Matrix, Vector)>,
    opts: &[String],
) -> Result<(), String> {
    let lr: f64 = flag(opts, "--lr", 0.05)?;
    let epochs: usize = flag(opts, "--epochs", 5000)?;

    let mut model = LinearRegression::new(lr, epochs);
    model.fit(x, y).map_err(fmt_err)?;
    check_finite(model.weights().as_slice(), model.bias())?;

    println!("\n--- linear_regression (lr={lr}, epochs={epochs}) ---");
    println!("weights: {:?}", model.weights().as_slice());
    println!("bias:    {:.6}", model.bias());

    report_regression("train", &model, x, y)?;
    if let Some((x_test, y_test)) = test {
        report_regression("test", &model, x_test, y_test)?;
    }
    Ok(())
}

fn run_logistic_regression(
    x: &Matrix,
    y: &Vector,
    test: Option<&(Matrix, Vector)>,
    opts: &[String],
) -> Result<(), String> {
    let lr: f64 = flag(opts, "--lr", 0.1)?;
    let epochs: usize = flag(opts, "--epochs", 5000)?;

    check_binary_labels(y)?;
    if let Some((_, y_test)) = test {
        check_binary_labels(y_test)?;
    }

    let mut model = LogisticRegression::new(lr, epochs);
    model.fit(x, y).map_err(fmt_err)?;
    check_finite(model.weights().as_slice(), model.bias())?;

    println!("\n--- logistic_regression (lr={lr}, epochs={epochs}) ---");
    println!("weights: {:?}", model.weights().as_slice());
    println!("bias:    {:.6}", model.bias());

    report_classification("train", &model, x, y)?;
    if let Some((x_test, y_test)) = test {
        report_classification("test", &model, x_test, y_test)?;
    }
    Ok(())
}

fn run_knn(
    x: &Matrix,
    y: &Vector,
    test: Option<&(Matrix, Vector)>,
    opts: &[String],
    regression: bool,
) -> Result<(), String> {
    let k: usize = flag(opts, "--k", 5)?;

    if !regression {
        check_binary_labels(y)?;
        if let Some((_, y_test)) = test {
            check_binary_labels(y_test)?;
        }
    }

    let mut model = KNearestNeighbors::new(k);
    model.fit(x, y).map_err(fmt_err)?;

    let name = if regression { "knn_regression" } else { "knn" };
    println!("\n--- {name} (k={k}) ---");

    report_knn("train", &model, x, y, regression)?;
    if let Some((x_test, y_test)) = test {
        report_knn("test", &model, x_test, y_test, regression)?;
    }
    Ok(())
}

fn run_kmeans(
    x: &Matrix,
    y: &Vector,
    test: Option<&(Matrix, Vector)>,
    opts: &[String],
    seed: u64,
) -> Result<(), String> {
    let k: usize = flag(opts, "--k", 3)?;
    let max_iters: usize = flag(opts, "--max-iters", 300)?;
    let n_init: usize = flag(opts, "--n-init", 10)?;

    // The labels are never used to fit; they only feed the purity report.
    let mut model = KMeans::new(k, max_iters, seed).with_n_init(n_init);
    model.fit(x).map_err(fmt_err)?;

    println!("\n--- kmeans (k={k}, max_iters={max_iters}, n_init={n_init}, seed={seed}) ---");
    println!("iterations: {}", model.iterations());
    println!("centroids (one row per cluster):");
    let c = model.centroids();
    for r in 0..c.rows {
        println!("  {r}: {:?}", &c.data[r * c.cols..(r + 1) * c.cols]);
    }

    report_kmeans("train", &model, x, y)?;
    if let Some((x_test, y_test)) = test {
        report_kmeans("test", &model, x_test, y_test)?;
    }
    Ok(())
}

fn report_regression(
    label: &str,
    model: &LinearRegression,
    x: &Matrix,
    y: &Vector,
) -> Result<(), String> {
    let preds = model.predict(x).map_err(fmt_err)?;
    print_regression_metrics(label, y, &preds)
}

fn print_regression_metrics(label: &str, y: &Vector, preds: &Vector) -> Result<(), String> {
    println!(
        "[{label}] n={} MSE={:.6} RMSE={:.6} R^2={:.6}",
        y.len(),
        mse(y, preds).map_err(fmt_err)?,
        rmse(y, preds).map_err(fmt_err)?,
        r2_score(y, preds).map_err(fmt_err)?
    );
    Ok(())
}

fn report_classification(
    label: &str,
    model: &LogisticRegression,
    x: &Matrix,
    y: &Vector,
) -> Result<(), String> {
    let labels = model.predict(x).map_err(fmt_err)?;
    let probs = model.predict_proba(x).map_err(fmt_err)?;
    println!(
        "[{label}] n={} accuracy={:.4} precision={:.4} recall={:.4} f1={:.4} log_loss={:.4}",
        y.len(),
        accuracy(y, &labels).map_err(fmt_err)?,
        precision(y, &labels).map_err(fmt_err)?,
        recall(y, &labels).map_err(fmt_err)?,
        f1_score(y, &labels).map_err(fmt_err)?,
        log_loss(y, &probs).map_err(fmt_err)?
    );
    Ok(())
}

fn report_knn(
    label: &str,
    model: &KNearestNeighbors,
    x: &Matrix,
    y: &Vector,
    regression: bool,
) -> Result<(), String> {
    if regression {
        let preds = model.predict_regression(x).map_err(fmt_err)?;
        return print_regression_metrics(label, y, &preds);
    }
    let preds = model.predict(x).map_err(fmt_err)?;
    println!(
        "[{label}] n={} accuracy={:.4} precision={:.4} recall={:.4} f1={:.4}",
        y.len(),
        accuracy(y, &preds).map_err(fmt_err)?,
        precision(y, &preds).map_err(fmt_err)?,
        recall(y, &preds).map_err(fmt_err)?,
        f1_score(y, &preds).map_err(fmt_err)?
    );
    Ok(())
}

fn report_kmeans(
    label: &str,
    model: &KMeans,
    x: &Matrix,
    y: &Vector,
) -> Result<(), String> {
    let clusters = model.predict(x).map_err(fmt_err)?;
    let inertia = model.inertia(x).map_err(fmt_err)?;

    let mut sizes = vec![0usize; model.centroids().rows];
    for &c in clusters.as_slice() {
        sizes[c as usize] += 1;
    }

    println!(
        "[{label}] n={} inertia={:.6} purity={:.4} sizes={:?}",
        y.len(),
        inertia,
        purity(&clusters, y),
        sizes
    );
    Ok(())
}

/// Fraction of rows whose label matches the most common label in their cluster.
/// 1.0 means every cluster contains a single label.
fn purity(clusters: &Vector, y: &Vector) -> f64 {
    let mut counts: HashMap<(usize, u64), usize> = HashMap::new();
    for (&c, &label) in clusters.as_slice().iter().zip(y.as_slice()) {
        *counts.entry((c as usize, label.to_bits())).or_insert(0) += 1;
    }

    let mut best: HashMap<usize, usize> = HashMap::new();
    for (&(cluster, _), &n) in &counts {
        let e = best.entry(cluster).or_insert(0);
        if n > *e {
            *e = n;
        }
    }
    best.values().sum::<usize>() as f64 / y.len() as f64
}

fn check_finite(weights: &[f64], bias: f64) -> Result<(), String> {
    if !bias.is_finite() || weights.iter().any(|w| !w.is_finite()) {
        return Err("training diverged (weights are NaN/inf). Try a smaller --lr or --scale".to_string());
    }
    Ok(())
}

fn check_binary_labels(y: &Vector) -> Result<(), String> {
    if y.as_slice().iter().any(|&v| v != 0.0 && v != 1.0) {
        return Err("this model needs labels (last CSV column) that are exactly 0 or 1".to_string());
    }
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

/// True if a value-less flag such as `--scale` is present.
fn has_flag(opts: &[String], name: &str) -> bool {
    opts.iter().any(|a| a == name)
}

fn fmt_err(e: LinalgError) -> String {
    format!("{e:?}")
}