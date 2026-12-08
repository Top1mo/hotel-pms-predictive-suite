"""Classification (IsCanceled) preprocessing - owned by the classification sub-team.

Fitted inside each training fold only (via the model Pipeline), never on validation/test.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.features.build_features import BookingFeatures
from src.preprocessing.common import categorical_pipeline

NUMERIC = """LeadTime ArrivalDateYear StaysInWeekendNights StaysInWeekNights Adults Children Babies IsRepeatedGuest PreviousCancellations PreviousBookingsNotCanceled Has_Company Arrival_Month_Sin Arrival_Month_Cos Is_Weekend_Arrival Total_Stay_Nights Total_Guests Is_Family""".split()
CATEGORICAL = """Meal Country MarketSegment DistributionChannel ReservedRoomType Agent CustomerType ArrivalDayOfWeek""".split()


def make_preprocessor(scale=True):
    steps = [('impute', SimpleImputer(strategy='median', keep_empty_features=True))]
    if scale:
        steps.append(('scale', StandardScaler()))
    columns = ColumnTransformer([
        ('numeric', Pipeline(steps), NUMERIC),
        ('categorical', categorical_pipeline('ignore', min_frequency=5, max_categories=50), CATEGORICAL)],
        remainder='drop', sparse_threshold=1.0)
    return Pipeline([('features', BookingFeatures()), ('columns', columns)])
