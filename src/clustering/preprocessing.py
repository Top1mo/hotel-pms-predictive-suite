"""Clustering preprocessing - owned by the clustering sub-team.

Clustering works on distances, so the scale of each feature decides how much it counts:
- LeadTime, Total_Stay_Nights, Total_Guests: long right tails -> log1p, then scale.
- Month is NOT used: it only spread the bookings around a circle and blurred the groups.
- Yes/no flags stay 0/1 and are NOT scaled: scaling a rare flag (3% ones) turns 1 into
  about 5.7, which would dominate the distance.
- Previous-booking history uses yes/no flags: the counts are 97-98% zeros with a few
  huge values (up to 21 and 72), which made the models split off tiny groups.
- Categories under 0.5% of bookings share one "infrequent" column. One-hot columns are multiplied by
  CATEGORY_WEIGHT: at full weight the 20+ category columns hid the booking behaviour (silhouette 0.15
  -> 0.30 on validation, stability unchanged).
- Quantile scaling scored even higher but was rejected: 99% of its small cluster was just LeadTime = 0.
- No outcomes (ADR, IsCanceled, ReservationStatus...) and no high-cardinality IDs
  (Agent, Country), so the clusters are not given the answer.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from src.features.build_features import BookingFeatures
from src.preprocessing.common import categorical_pipeline

CLUSTER_NUMERIC = 'LeadTime Total_Stay_Nights Total_Guests'.split()
CLUSTER_FLAGS = 'IsRepeatedGuest Has_Company Is_Family Has_Prev_Cancellation Has_Prev_Booking'.split()
CLUSTER_CATEGORICAL = ['Meal', 'MarketSegment', 'CustomerType', 'ReservedRoomType']
CATEGORY_WEIGHT = 0.25


def weight(X, w):
    return X * w


def make_preprocessor(scale=True):
    steps = [('impute', SimpleImputer(strategy='median', keep_empty_features=True)),     # 1. missing -> median
            ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one'))]      # 2.shrink big values (log of 1 + x)
    if scale:
        steps.append(('scale', StandardScaler()))
    columns = ColumnTransformer([
        ('numeric', Pipeline(steps), CLUSTER_NUMERIC),   # fill → log → scale
        ('flags', SimpleImputer(strategy='most_frequent', keep_empty_features=True), CLUSTER_FLAGS), # fill with the most common value; no scaling, stays 0/1
        ('categorical', Pipeline([
            ('onehot', categorical_pipeline('infrequent_if_exist', min_frequency=0.005)),   # text → one-hot; categories under 0.5% grouped
            ('weight', FunctionTransformer(weight, kw_args={'w': CATEGORY_WEIGHT}, accept_sparse=True,
                                           feature_names_out='one-to-one'))]), CLUSTER_CATEGORICAL)],      # categories count less
        remainder='drop', sparse_threshold=1.0)   # remainder='drop': removed
    return Pipeline([('features', BookingFeatures()), ('columns', columns)])

