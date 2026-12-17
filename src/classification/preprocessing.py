"""Classification (IsCanceled) preprocessing - owned by the classification sub-team.

Fitted inside each training fold only (via the model Pipeline), never on validation/test.

Prediction-time assumption: features are those known at booking time. Columns that
accumulate or are decided after booking (ReservationStatus, ReservationStatusDate,
AssignedRoomType, BookingChanges, RequiredCarParkingSpaces, TotalOfSpecialRequests)
are deliberately NOT used; `remainder='drop'` enforces this.

Usage:
    make_preprocessor(scale=True)                  # logistic regression, SVM, kNN
    make_preprocessor(scale=False)                 # random forest, XGBoost, LightGBM
    make_preprocessor(scale=False, sparse=False)  # HistGradientBoosting (needs dense)
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from src.features.build_features import BookingFeatures
from src.preprocessing.common import categorical_pipeline

# Right-skewed counts: log1p helps linear / distance-based models, trees don't need it.
SKEWED = ['LeadTime', 'PreviousCancellations', 'PreviousBookingsNotCanceled']

# Missing values here are created by cleaning.py (impossible values) or are genuinely
# unknown, so keep a flag that says "this value was missing".
INDICATOR_COLUMNS = ['Children', 'Babies']

OTHER_NUMERIC = """ArrivalDateYear StaysInWeekendNights StaysInWeekNights Adults IsRepeatedGuest
Has_Company Arrival_Month_Sin Arrival_Month_Cos Is_Weekend_Arrival Total_Stay_Nights
Total_Guests Is_Family""".split()
OTHER_NUMERIC = [c for c in OTHER_NUMERIC]

# Children / Babies are kept separate so only they get missing-indicators.
NUMERIC = SKEWED + ['Children', 'Babies'] + [c for c in OTHER_NUMERIC]

CATEGORICAL = """Meal Country MarketSegment DistributionChannel ReservedRoomType Agent
CustomerType ArrivalDayOfWeek""".split()

# Known at booking and usually very predictive. Off by default; enable only if the
# team agrees it is a legitimate booking-time feature and documents the choice.
OPTIONAL_CATEGORICAL = ['DepositType']


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


def _numeric_pipeline(scale, log_transform, add_indicator):
    steps = [('impute', SimpleImputer(strategy='median', keep_empty_features=True,
                                      add_indicator=add_indicator))]
    if log_transform:
        steps.append(('log', FunctionTransformer(_log1p, feature_names_out='one-to-one')))
    if scale:
        steps.append(('scale', StandardScaler()))
    return Pipeline(steps)


def make_preprocessor(scale=True, use_year=True, use_deposit=False, sparse=True):
    """Build the classification preprocessor.

    scale      True for linear / distance models (also applies log1p to skewed counts).
    use_year   False drops ArrivalDateYear (it cannot extrapolate beyond 2015-2017;
               compare with and without it, especially under a time-based split).
    use_deposit True adds DepositType (see OPTIONAL_CATEGORICAL).
    sparse     False forces dense output (needed by HistGradientBoosting).
    """
    other = [c for c in OTHER_NUMERIC if use_year or c != 'ArrivalDateYear']
    categorical = CATEGORICAL + (OPTIONAL_CATEGORICAL if use_deposit else [])

    columns = ColumnTransformer([
        ('skewed', _numeric_pipeline(scale, log_transform=scale, add_indicator=False), SKEWED),
        ('flagged', _numeric_pipeline(scale, log_transform=False, add_indicator=True),
         INDICATOR_COLUMNS),
        ('numeric', _numeric_pipeline(scale, log_transform=False, add_indicator=False), other),
        ('categorical', categorical_pipeline('ignore', min_frequency=5, max_categories=50),
         categorical)],
        remainder='drop', sparse_threshold=1.0 if sparse else 0.0)
    return Pipeline([('features', BookingFeatures()), ('columns', columns)])
