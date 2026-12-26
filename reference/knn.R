# reference/knn.R
# Checks the Rust k-NN against class::knn (classification) and a brute-force
# base-R implementation (regression).
# Run from the repo root: Rscript reference/knn.R

library(class)
options(digits = 10)

k <- 5

# Population-SD standardization, like the Rust StandardScaler
pop_scale <- function(x) (x - mean(x)) / sqrt(mean((x - mean(x))^2))
load_scaled <- function(path) {
  d <- read.csv(path)
  list(
    X = as.data.frame(lapply(d[, -ncol(d), drop = FALSE], pop_scale)),
    y = d[[ncol(d)]]
  )
}

# classification
cl <- load_scaled("data/classify.csv")
pred <- as.numeric(as.character(knn(train = cl$X, test = cl$X, cl = factor(cl$y), k = k)))

tp <- sum(pred == 1 & cl$y == 1)
fp <- sum(pred == 1 & cl$y == 0)
fn <- sum(pred == 0 & cl$y == 1)
safe_div <- function(a, b) if (b == 0) 0 else a / b
precision <- safe_div(tp, tp + fp)
recall    <- safe_div(tp, tp + fn)
f1        <- safe_div(2 * precision * recall, precision + recall)
cat("knn classification (classify.csv)\n")
cat(sprintf("accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f\n",
            mean(pred == cl$y), precision, recall, f1))

# regression: mean target of the k nearest rows (each row counts as its own neighbor)
rg <- load_scaled("data/big.csv")
D <- as.matrix(dist(rg$X))
preds <- sapply(seq_len(nrow(D)), function(i) mean(rg$y[order(D[i, ])[1:k]]))
mse_ <- mean((rg$y - preds)^2)
r2   <- 1 - sum((rg$y - preds)^2) / sum((rg$y - mean(rg$y))^2)
cat("\nknn regression (big.csv)\n")
cat(sprintf("MSE=%.6f RMSE=%.6f R^2=%.6f\n", mse_, sqrt(mse_), r2))