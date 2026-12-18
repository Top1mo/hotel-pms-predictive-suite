"""Classification branch 535b49e, 20 draws from the original distributions."""
from scipy.stats import loguniform, randint, uniform

# More trees and a smaller learning rate than the baseline.
# (lr 0.3, 100 trees), plus row/column sampling and regularisation.
PARAMS = {
    "model__n_estimators": randint(200, 700),
    "model__learning_rate": loguniform(0.02, 0.15),
    "model__max_depth": randint(3, 8),
    "model__min_child_weight": randint(1, 11),
    "model__subsample": uniform(0.7, 0.3),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__reg_lambda": loguniform(0.5, 20),
}



