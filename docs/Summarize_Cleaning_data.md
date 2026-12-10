# Data Cleaning Summary — H2 (City Hotel)

This file explains every step of the data cleaning, what was found, what was done, and why.
The code is in `src/preprocessing/cleaning.py`; `python main.py prepare` runs it.

## How to use the clean data

Run once from the project root:

```
python main.py prepare
```

This creates:

| File | What it is |
|---|---|
| `data/cleaned/H2_cleaned.csv` | **The official clean dataset** (all 53,274 bookings, before splitting) |
| `data/splits/train.csv`, `validation.csv`, `test.csv` | The same clean data split 60/20/20 (grouped) |
| `outputs/person3/preparation_report.json` | Numbers from every cleaning step |

Load it in code (dates and types come back correctly):

```python
from src.data.prepare import load_clean, load_partition
df = load_clean()                    # full clean data, for EDA / clustering profiles
train = load_partition("train")      # for training models
```

Use **train** for fitting models and **validation** for tuning. Keep **test** for the final evaluation only.

| | Rows | Columns |
|---|---|---|
| Raw data (`data/raw/H2.csv`) | 79,330 | 31 |
| Clean data (`data/cleaned/H2_cleaned.csv`) | **53,274** | **31** (`ArrivalDateWeekNumber` dropped, `ArrivalDate` added) |
| Train / validation / test | 31,965 / 10,689 / 10,620 | |

**Main rule:** cleaning only uses **fixed rules** (the same answer whatever the data is).
Anything **learned from the data** (filling missing values with a median, scaling, one-hot encoding)
is done later inside the pipeline, fitted on the training data only, so no information leaks from the test set.

---

## 1. Hidden spaces and `NULL` markers

**What we found:** 7 text columns are padded with spaces because the data was exported from a database with
fixed-width fields. For example, every `Agent` value is 11 characters long: `'          6'`, and missing values
are written as `'       NULL'`.

| Column | Values with extra spaces |
|---|---|
| `Meal`, `ReservedRoomType`, `AssignedRoomType`, `DepositType`, `Agent`, `Company` | all 79,330 |
| `Country` | 24 |

**Problem:**
- pandas reads `Agent` and `Company` as text instead of numbers.
- `'       NULL'` is not recognised as missing, so missing values look like 0 missing.
- `'HB       '` and `'HB'` would count as two different categories.

**What we did:**
- Removed spaces at the start and end of every text value (`.str.strip()`).
- Turned `NULL`, `NA`, empty text and `Undefined` into real missing values.

**Result:** `Agent` has 8,131 missing values (no travel agent = booked directly) and `Company` has 75,641
(no company = private booking). These are **not errors**: a missing value here means "none".

---

## 2. Bookings with no guests

**What we found:** 167 bookings have 0 adults, 0 children and 0 babies.

**What we did:** removed them.

**Why:** a booking with nobody in it is not a real stay.

---

## 3. Duplicate rows

**What we found:** 25,902 rows are exact copies of another row (same value in **all 31 columns**).

**What we did:** removed exact copies, keeping the first one. After removing the zero-guest rows first,
**25,889** duplicates were removed (13 of the duplicates were zero-guest rows, already removed in step 2).

`79,330 − 167 − 25,889 = 53,274`

**Only exact copies were removed.** Bookings that share the same details but differ in any column
(for example one canceled and one not) were **kept**, because they are different bookings.
5,392 such rows remain; the grouped split keeps identical booking details in the same split.

**What the duplicates are:**

| | Duplicate rows | All rows |
|---|---|---|
| `Groups` market segment | 39.4% | 17.6% |
| `Offline TA/TO` market segment | 34.3% | 21.1% |
| `Non Refund` deposit | 39.9% | 16.2% |
| Cancel rate | 61.3% | 41.7% |

The largest set of identical rows has 180 copies. This points to **block bookings**: a group or tour operator
reserving many rooms at once, where each room becomes an identical row.

**Why we removed them:**
- If copies end up in both train and test, the model is tested on rows it has already seen, so the score is falsely high.
- A block of 180 identical rows would count 180 times more than a single booking, so the model would lean too much on a few group bookings.
- No booking pattern is lost: the 31,748 rows involved in duplication contain 5,846 different patterns, and all of them stay.

**Limitation:** the data has no booking ID or customer ID, so some duplicates may be real separate rooms.
Removing them changes the cancel rate from **41.7% to 30.1%**. Results therefore describe **unique bookings**,
not all rooms. An alternative we considered: keep one row per pattern and give it a weight equal to its number of copies (`sample_weight`).

---

## 4. Impossible values set to missing

Values that are impossible (not just rare) were set to missing (`NaN`). The pipeline fills them later
from the training data. Only the wrong value is changed; the rest of the booking is kept.

### `Babies`: 9 and 10

| Babies | Bookings |
|---|---|
| 0 | 52,905 |
| 1 | 361 |
| 2 | 6 |
| 9 | 1 |
| 10 | 1 |

- 10 babies with 2 adults in a normal room D at €84, and 9 babies with 1 adult on a corporate booking, are not realistic.
- 1 and 2 babies are kept: rare but real (2 can be twins).
- We set them to missing instead of 0, because we know the value is wrong but not what it should be.

**Why `Babies` is kept as its own column (not merged into `Children`):**

| 2 adults + ... | Average price per night | Cancel rate |
|---|---|---|
| no kids | €105.3 | 30% |
| 1 child | €131.3 | 34.5% |
| 1 baby | €105.3 | 17.3% |

A child raises the price, a baby does not, and bookings with babies cancel half as often.
Merging the columns would lose this information.

### `ADR`: 5,400

One booking has a price of **€5,400 per night**: 2 adults, 1 night, room **A**, March 2016, canceled.

| Room type | Average price | Highest price |
|---|---|---|
| A | €99 | €510 |
| G (most expensive) | €202 | €372 |

- Room A is one of the cheapest rooms, and the guest was not upgraded.
- March is one of the cheapest months (average €94).
- €5,400 is about 27 times the highest price of any other room type.
- Most likely a typo (for example 54.00 entered as 5400).

Other high prices (€510, €451, €375 ...) are rare but realistic and were **kept**.

---

## 5. `Undefined` categories

| Column | `Undefined` rows |
|---|---|
| `MarketSegment` | 2 |
| `DistributionChannel` | 4 |

`Undefined` means the value is unknown, so it was turned into a missing value.

---

## 6. Columns, types and dates

- `ArrivalDateWeekNumber` is **dropped**: it repeats the arrival date and does not follow the normal calendar
  week (usually 1 higher). Seasonality is covered by the month (sin/cos features).
- `ReservationStatusDate`: text → real date. A CSV stores dates as text, and pandas does not convert them automatically.
- New column `ArrivalDate`: built from `ArrivalDateYear` + `ArrivalDateMonth` (month name → number) + `ArrivalDateDayOfMonth`.
  Arrivals run from **2015-07-01 to 2017-08-31**.
- `Children` and `Babies` show as decimals (0.0, 1.0) because they contain missing values; the values are still
  whole numbers. `load_clean()` reads the dates back as real dates.

---

## 7. What we kept on purpose

| Finding | Rows | Decision | Reason |
|---|---|---|---|
| `ADR` = 0 | 953 | Keep | Half are `Complementary` (free stays given by the hotel); a regression-only decision |
| 0 nights | 231 | Keep | 94% checked out the same day. **All have ADR = 0** because ADR is per night, so the **regression task should drop them** |
| 0 adults with children | 219 | Keep | Probably a wrong `Adults` value, but the true value is unknown |
| `IsRepeatedGuest` does not match history columns | 189 + 817 | Keep | Probably different systems or definitions; cannot be fixed |
| `PreviousCancellations` spike at 11 | 27 | Keep | Probably one company or agent; handled later with `log1p` for clustering |
| Long stays (max 48 nights) | 3 over 30 | Keep | Realistic |
| `LeadTime` up to 629 days | — | Keep | Possible for early bookings |
| Rare categories (`Meal` FB: 11, room `C`: 13) | — | Keep | The pipeline groups rare categories (`min_frequency`) |
| Other outliers | — | Keep | Rare but realistic; handled per task |

---

## 8. Missing values left for the pipeline

| Column | Missing | Meaning |
|---|---|---|
| `Company` | 50,509 | No company (private booking) |
| `Agent` | 5,543 | No travel agent (booked directly) |
| `Children` | 4 | Unknown in the source |
| `DistributionChannel` | 4 | Was `Undefined` |
| `Country` | 3 | Not recorded |
| `Babies` | 2 | Were 9 and 10 |
| `MarketSegment` | 2 | Was `Undefined` |
| `ADR` | 1 | Was 5,400 |

These are **not filled during cleaning**. The pipeline fills them using statistics from the training data only.
For count columns (`Babies`, `Children`, `Adults`), `most_frequent` is safer than `median`,
because it always gives a real whole number (a median can be 0.5).

---

## 9. Final result

| | Value |
|---|---|
| Rows | 53,274 |
| Columns | 31 |
| Rows removed | 26,056 (167 zero-guest + 25,889 duplicates) = 32.8% |
| Values set to missing | 9 (2 `Babies`, 1 `ADR`, 2 + 4 `Undefined`) |
| Cancel rate | 30.1% |
| Split (train / validation / test) | 31,965 / 10,689 / 10,620 |

---

## 10. Other findings (useful for the leakage audit)

**`ReservationStatus` matches `IsCanceled` perfectly:**

| `ReservationStatus` | `IsCanceled` = 0 | `IsCanceled` = 1 |
|---|---|---|
| Check-Out | 37,239 | 0 |
| Canceled | 0 | 15,288 |
| No-Show | 0 | 747 |

It is the answer itself, so it can never be a feature.

**`AssignedRoomType` is only known at check-in:** 11% of bookings got a different room than reserved,
and those bookings cancel only 5.3% of the time (vs 33.2% otherwise), because canceled bookings never reach
check-in. Using it would secretly tell the model "this guest arrived". `ReservedRoomType` is known at booking and is safe.

---

## What each task should know

- **Regression (ADR):** the booking with ADR 5,400 now has a missing ADR, and `task_data` drops it automatically.
  Also drop the 231 zero-night bookings (their ADR is always 0, not a real price).
- **Classification (IsCanceled):** all 53,274 bookings can be used.
- **Clustering:** all 53,274 bookings can be used; outcomes are only used afterwards to describe clusters.
- **Impossible babies in new bookings** (for example in the app) are also handled by `build_features.py`.
- The split changed from 31,921 / 10,650 / 10,703 to 31,965 / 10,689 / 10,620 when the babies fix was added
  (the split groups bookings by their input values). **Rerun `python main.py prepare` and retrain** after pulling.
