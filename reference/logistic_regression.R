options(digits = 10)

d <- read.csv("data/classify.csv")

# Standardize with the population SD (divide by n), like the Rust StandardScaler.
# R's scale() divides by n - 1, so it would differ slightly.
pop_scale <- function(x) (x - mean(x)) / sqrt(mean((x - mean(x))^2))
d_scaled <- data.frame(
  x1    = pop_scale(d$x1),
  x2    = pop_scale(d$x2),
  label = d$label
)

# Same metric definitions as src/metrics.rs.
# Label 1 is the positive class. A metric is 0 when its denominator is 0.
# Log loss clamps probabilities to [1e-15, 1 - 1e-15].
report <- function(y, p) {
  pred <- as.numeric(p >= 0.5)
  tp <- sum(pred == 1 & y == 1)
  fp <- sum(pred == 1 & y == 0)
  fn <- sum(pred == 0 & y == 1)
  safe_div <- function(a, b) if (b == 0) 0 else a / b
  precision <- safe_div(tp, tp + fp)
  recall    <- safe_div(tp, tp + fn)
  f1        <- safe_div(2 * precision * recall, precision + recall)
  pc <- pmin(pmax(p, 1e-15), 1 - 1e-15)
  ll <- -mean(y * log(pc) + (1 - y) * log(1 - pc))
  cat(sprintf("accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f log_loss=%.4f\n",
              mean(pred == y), precision, recall, f1, ll))
}

# example 1: standardized features (compare with the Rust --scale run)
fit_scaled <- glm(label ~ x1 + x2, data = d_scaled, family = binomial)
cat("Standardized features\n")
print(coef(fit_scaled))   # (Intercept) = bias, then x1, x2 = weights
report(d_scaled$label, fitted(fit_scaled))

# example 2: raw features (coefficients in the original units)
fit_raw <- glm(label ~ x1 + x2, data = d, family = binomial)
cat("\nRaw features\n")
print(coef(fit_raw))
report(d$label, fitted(fit_raw))

# Sanity check: undoing the scaling should give the raw coefficients.
mu <- c(mean(d$x1), mean(d$x2))
sdv <- c(sqrt(mean((d$x1 - mu[1])^2)), sqrt(mean((d$x2 - mu[2])^2)))
w <- coef(fit_scaled)[c("x1", "x2")] / sdv
b <- coef(fit_scaled)["(Intercept)"] - sum(coef(fit_scaled)[c("x1", "x2")] * mu / sdv)
cat("\nRaw coefficients recovered from the standardized fit:\n")
print(c(b, w))