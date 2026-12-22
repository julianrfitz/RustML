# example 1
X <- matrix(c(1,1, 2,1, 1,3, 3,2, 4,3, 5,1), ncol = 2, byrow = TRUE)
y <- c(6, 9, 2, 10, 11, 18)

fit   <- lm(y ~ X)
preds <- fitted(fit)

print(coef(fit))                          # intercept, x1, x2
cat("MSE: ", mean((y - preds)^2), "\n")
cat("RMSE:", sqrt(mean((y - preds)^2)), "\n")
cat("R^2: ", 1 - sum((y - preds)^2) / sum((y - mean(y))^2), "\n")
cat("Prediction for (4, 1):", sum(coef(fit) * c(1, 4, 1)), "\n")


# example 2
d <- data.frame(
  x1 = c(1, 2, 1, 3, 4, 5),
  x2 = c(1, 1, 3, 2, 3, 1),
  y  = c(6.3, 8.7, 2.4, 9.8, 11.5, 17.6)
)

fit <- lm(y ~ x1 + x2, data = d)

options(digits = 15)
print(coef(fit))                   # (Intercept), x1, x2
print(summary(fit)$r.squared)      # R^2
print(mean(residuals(fit)^2))      # MSE