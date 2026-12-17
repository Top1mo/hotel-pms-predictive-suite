"""Clustering preprocessing - owned by the clustering sub-team.

Clustering works on distances, so the scale of each feature decides how much it counts:
- LeadTime, Total_Stay_Nights, Total_Guests: long right tails -> log1p, then scale.
- Month sin/cos: already between -1 and 1.
- Yes/no flags stay 0/1 and are NOT scaled: scaling a rare flag (3% ones) turns 1 into
  about 5.7, which would dominate the distance.
- Previous-booking history uses yes/no flags: the counts are 97-98% zeros with a few
  huge values (up to 21 and 72), which made the models split off tiny groups.
- Categories under 0.5% of bookings share one "infrequent" column.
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
CLUSTER_CYCLIC = 'Arrival_Month_Sin Arrival_Month_Cos'.split()
CLUSTER_FLAGS = 'IsRepeatedGuest Has_Company Is_Family Has_Prev_Cancellation Has_Prev_Booking'.split()
CLUSTER_CATEGORICAL = ['Meal', 'MarketSegment', 'CustomerType', 'ReservedRoomType']


def make_preprocessor(scale=True):
    steps = [('impute', SimpleImputer(strategy='median', keep_empty_features=True)),     # 1. missing -> median
            ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one'))]      # 2.shrink big values (log of 1 + x)
    if scale:
        steps.append(('scale', StandardScaler()))
    columns = ColumnTransformer([
        ('numeric', Pipeline(steps), CLUSTER_NUMERIC),   # fill → log → scale
        ('cyclic', SimpleImputer(strategy='median', keep_empty_features=True), CLUSTER_CYCLIC),   # fill missing only (already −1 to 1)
        ('flags', SimpleImputer(strategy='most_frequent', keep_empty_features=True), CLUSTER_FLAGS), # fill with the most common value; no scaling, stays 0/1
        ('categorical', categorical_pipeline('infrequent_if_exist', min_frequency=0.005), CLUSTER_CATEGORICAL)],  # text → one-hot; categories under 0.5% grouped
        remainder='drop', sparse_threshold=1.0)   # remainder='drop': removed
    return Pipeline([('features', BookingFeatures()), ('columns', columns)])

# Smaller "core" feature set (idea from a Kaggle clustering notebook that used only a few numeric
# features). Used only by kmeans_core.py: the one-hot categories (Meal, MarketSegment, CustomerType,
# ReservedRoomType) and 4 of the 5 flags are left out, so the distance is driven by lead time, stay
# length, group size, season and whether children come. Higher silhouette, but no Families group.
CLUSTER_CORE_FLAGS = ['Is_Family']


def make_core_preprocessor():
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                        ('scale', StandardScaler())])
    columns = ColumnTransformer([
        ('numeric', numeric, CLUSTER_NUMERIC),
        ('cyclic', SimpleImputer(strategy='median', keep_empty_features=True), CLUSTER_CYCLIC),
        ('flags', SimpleImputer(strategy='most_frequent', keep_empty_features=True), CLUSTER_CORE_FLAGS)],
        remainder='drop', sparse_threshold=0)
    return Pipeline([('features', BookingFeatures()), ('columns', columns)])
