"""Shared preprocessing pieces used by every task (regression, classification, clustering).

Change this file only after the whole team agrees: all three tasks depend on it.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

# Booking-time source columns every task starts from (no outcomes, no lifecycle columns).
# splits.py also uses this list to group identical bookings across train/validation/test.
SOURCE_FEATURES = """LeadTime ArrivalDateYear ArrivalDateMonth ArrivalDateDayOfMonth StaysInWeekendNights StaysInWeekNights Adults Children Babies Meal Country MarketSegment DistributionChannel IsRepeatedGuest PreviousCancellations PreviousBookingsNotCanceled ReservedRoomType Agent Company CustomerType""".split()
TARGETS = {'regression': 'ADR', 'classification': 'IsCanceled'}
TASKS = ('regression', 'classification', 'clustering')


def task_data(frame, task):
    """Inputs X (and target y for supervised tasks) for one task."""
    if task not in TASKS:
        raise ValueError(f'Unknown task: {task}')
    if task in TARGETS:
        # A missing target cannot be learned (e.g. ADR 5,400 set to missing in cleaning)
        frame = frame.loc[frame[TARGETS[task]].notna()]
    X = frame.loc[:, SOURCE_FEATURES].copy()
    for c in X.select_dtypes(include=['object', 'string']).columns:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X, frame[TARGETS[task]].copy() if task in TARGETS else None


def category_strings(frame):
    return frame.astype('string').astype(object).where(frame.notna(), np.nan)


def categorical_pipeline(handle_unknown, min_frequency, max_categories=None):
    """Categories -> text, missing -> 'Missing', then one-hot (sparse)."""
    return Pipeline([
        ('strings', FunctionTransformer(category_strings, feature_names_out='one-to-one')),    #  1. make sure categories are text
        ('impute', SimpleImputer(strategy='constant', fill_value='Missing', keep_empty_features=True)),     # 2. empty → "Missing"
        ('encode', OneHotEncoder(handle_unknown=handle_unknown, min_frequency=min_frequency,        # 3. text → 0/1 columns
                                 max_categories=max_categories, sparse_output=True))])
