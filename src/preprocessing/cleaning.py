"""Deterministic cleaning; statistical imputation is fitted in training pipelines.

Every rule here is fixed (nothing is learned from the data), so it is safe before the split.
Full explanation of each step: docs/Summarize_Cleaning_data.md.

Steps, in order:
1. Normalize categories: strip padding spaces, NULL / empty / Undefined -> missing.
2. Remove bookings with nobody in them (0 adults, 0 children, 0 babies).
3. Remove exact full-row duplicates (keep the first copy).
4. Impossible values -> missing (only that value; the booking is kept).
5. Drop columns no task needs.
6. Dates: ReservationStatusDate text -> real date; new ArrivalDate from year + month + day.
"""
import numpy as np
import pandas as pd
from src.data.loader import CATEGORICAL_COLUMNS

# Values above these limits are impossible, not just rare:
# - Babies: 9 and 10 babies with 1-2 adults in a standard room (0, 1, 2 are realistic).
# - ADR: 5,400 per night for room A, 1 night, March (every other booking is at most 510).
IMPOSSIBLE_LIMITS = {'Babies': 2, 'ADR': 1000}

# ArrivalDateWeekNumber repeats the arrival date and does not follow the normal calendar
# week (usually 1 higher), so no task uses it.
UNNEEDED_COLUMNS = ['ArrivalDateWeekNumber']


def normalize_categories(df):
    df = df.copy()
    for column in CATEGORICAL_COLUMNS:
        if column in df:
            df[column] = df[column].astype('string').str.strip().replace(
                {'NULL': pd.NA, '': pd.NA, 'Undefined': pd.NA})
    return df


def eligible_rows(df):
    # Unknown child count is not proof that all guest counts are zero.
    zero_guests = df[['Adults', 'Children', 'Babies']].eq(0).fillna(False).all(axis=1)
    return df.loc[~zero_guests].copy()


def impossible_masks(df):
    return {column: df[column] > limit for column, limit in IMPOSSIBLE_LIMITS.items()}


def fix_impossible_values(df):
    """Set impossible values to missing; pipelines impute them from training rows only.

    Missing instead of a guessed value: we know the value is wrong, not what it should be.
    A missing ADR is a missing regression target, so task_data drops that row for regression.
    """
    df = df.copy()
    for column, mask in impossible_masks(df).items():
        df[column] = df[column].astype('float64')
        df.loc[mask, column] = np.nan
    return df


def drop_unneeded_columns(df):
    return df.drop(columns=[c for c in UNNEEDED_COLUMNS if c in df])


MONTHS = {m: i for i, m in enumerate(['January', 'February', 'March', 'April', 'May', 'June', 'July',
                                      'August', 'September', 'October', 'November', 'December'], 1)}


def add_dates(df):
    """A CSV stores dates as text; give the team real dates to work with."""
    df = df.copy()
    df['ReservationStatusDate'] = pd.to_datetime(df['ReservationStatusDate'])
    df['ArrivalDate'] = pd.to_datetime(dict(year=df['ArrivalDateYear'],
                                            month=df['ArrivalDateMonth'].map(MONTHS),
                                            day=df['ArrivalDateDayOfMonth']))
    return df


def clean_dataset(df):
    df = eligible_rows(normalize_categories(df))
    # Full-row duplicates only; distinct outcomes must not be discarded.
    # Preserve the first original row ID for the split audit manifest.
    df = df.drop_duplicates(keep='first')
    # After deduplication, so the duplicate count is not affected.
    df = fix_impossible_values(df)
    return add_dates(drop_unneeded_columns(df))


def cleaning_report(raw, clean):
    normalized = normalize_categories(raw)
    eligible = eligible_rows(normalized)
    deduplicated = eligible.drop_duplicates(keep='first')
    impossible = {f'set_missing_impossible_{column}': int(mask.sum())
                  for column, mask in impossible_masks(deduplicated).items()}
    return {
        'input_rows': len(raw),
        'removed_known_zero_guest_rows': len(normalized) - len(eligible),
        'removed_exact_duplicate_rows': int(eligible.duplicated().sum()),
        **impossible,
        'dropped_columns': [c for c in UNNEEDED_COLUMNS if c in raw],
        'retained_rows': len(clean),
        'exact_duplicates_remaining': int(clean.duplicated().sum()),
        'policy': 'Normalize categories; remove known zero-guest rows; remove exact full-row '
                  'duplicates before splitting; set impossible values (Babies > 2, ADR > 1000) '
                  'to missing; drop ArrivalDateWeekNumber; add real dates. Retain realistic extremes and missing '
                  'values. Group identical booking inputs across splits even when outcomes differ.'
    }
