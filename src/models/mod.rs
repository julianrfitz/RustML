pub mod linear_regression;
pub mod logistic_regression;
pub mod knn;
mod util;
pub mod kmeans;

pub use linear_regression::LinearRegression;
pub use logistic_regression::LogisticRegression;
pub use knn::KNearestNeighbors;
pub use kmeans::KMeans;