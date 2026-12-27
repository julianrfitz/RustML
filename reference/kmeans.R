# reference/kmeans.R
# Checks the Rust k-means against R's kmeans() on classify.csv.
# Run from the repo root: Rscript reference/kmeans.R

options(digits = 10)

k <- 2

pop_scale <- function(x) (x - mean(x)) / sqrt(mean((x - mean(x))^2))

d <- read.csv("data/classify.csv")
X <- as.data.frame(lapply(d[, -ncol(d), drop = FALSE], pop_scale))
y <- d[[ncol(d)]]

# Lloyd's algorithm with many random starts. This finds the best local
# optimum, which Rust should also reach on data this well separated.
set.seed(1)
fit <- kmeans(X, centers = k, nstart = 25, iter.max = 300, algorithm = "Lloyd")

ord <- order(fit$centers[, 1])
cat("centroids (sorted by first feature)\n")
print(fit$centers[ord, ])

cat(sprintf("\ninertia=%.6f\n", fit$tot.withinss))
cat("sizes=", fit$size[ord], "\n")

tab <- table(fit$cluster, y)
cat(sprintf("purity=%.4f\n", sum(apply(tab, 1, max)) / length(y)))