"""Row-local features; no fitted statistics or target information."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
MONTHS = {m: i+1 for i,m in enumerate(['January','February','March','April','May','June','July','August','September','October','November','December'])}

# More than 2 babies in one booking is impossible (the data had 9 and 10). cleaning.py already
# fixes the training data; this repeats the rule for new bookings typed into the app.
MAX_BABIES = 2

def engineer_features(df):
    df = df.copy()
    df['Babies'] = df['Babies'].astype(float).where(df['Babies'] <= MAX_BABIES)   # impossible -> missing
    company = df['Company'].astype('string').str.strip().replace({'NULL': pd.NA, '': pd.NA, 'Undefined': pd.NA})
    df['Has_Company'] = company.notna().astype(int)
    month = df['ArrivalDateMonth'].map(MONTHS).astype(float)
    date = pd.to_datetime(dict(year=df['ArrivalDateYear'], month=month, day=df['ArrivalDateDayOfMonth']), errors='raise')
    df['Arrival_Month_Sin'] = np.sin(2*np.pi*month/12)
    df['Arrival_Month_Cos'] = np.cos(2*np.pi*month/12)
    df['ArrivalDayOfWeek'] = date.dt.day_of_week.astype(float)
    df['Is_Weekend_Arrival'] = (date.dt.day_of_week >= 5).astype(int)
    df['Total_Stay_Nights'] = df['StaysInWeekendNights'] + df['StaysInWeekNights']
    guest_cols = df[['Adults', 'Children', 'Babies']]
    df['Total_Guests'] = guest_cols.fillna(0).sum(axis=1).where(~guest_cols.isna().all(axis=1), np.nan)
    # Yes/no history flags (used by clustering): the counts are 97-98% zeros with a few
    # huge values (up to 21 and 72), which made distance-based models split off tiny groups.
    df['Has_Prev_Cancellation'] = (df['PreviousCancellations'] > 0).astype(int)
    df['Has_Prev_Booking'] = (df['PreviousBookingsNotCanceled'] > 0).astype(int)
    kids_missing = df[['Children', 'Babies']].isna().all(axis=1)
    has_kids = (df['Children'].fillna(0) > 0) | (df['Babies'].fillna(0) > 0)
    df['Is_Family'] = np.where(kids_missing, np.nan, has_kids.astype(float))
    return df

class BookingFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return engineer_features(X)
