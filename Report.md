# History of findings
-This is a history of findings to make report writing and documentaion easier for the team and help with the flow of the project

## 

### List
    1. Data has 32.65% duplicates dropping them drops sample count from 79,330 to ~53,428 Duplicates: 25902 (32.65%)

    2. removed illogical data (adults + childrens +babies = 0) to become 53,274 not much but noted

    3. company should be neglected as a feature as its 95 percent null but that will be decided by 3ada and omar 
    
    4. company has alot of nulls but it won't be neglected because the nulls means there is no company so it will by converted 
    in to a has_company flag

    5. the nulls in agent feature will be replaced with "no_agent"

    6. the nulls in country it will be replaced with the mode "prt" and the nulls in children will be replaced with the median "0"
    
    7.there are features that will cause leakage so we droped as the prediction point is the booking time

     ReservationStatus , ReservationStatusDate , AssignedRoomType , BookingChanges

    8. Created Arrival_Month_Num, ArrivalDayOfWeek, and Is_Weekend_Arrival, and dropped the original raw year, month, week, and day columns.

    9. combine StaysInWeekendNights + StaysInWeekNights into Total_Stay_Nights, and combine Adults + Children + Babies into Total_Guests. Also add an Is_Family flag.

    10. take care of the target in every pipeline: ADR is the target for regression, IsCanceled for classification, and clustering has no target. The target must never be in the inputs, and the same goes for the other leakage columns: ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, and the borderline ones (RequiredCarParkingSpaces, DaysInWaitingList, TotalOfSpecialRequests).  3asy , mohamed

    (Bedo & 3asy)
    11. duplicates are mostly block bookings: 39% are Groups and 34% Offline TA/TO (vs 18% and 21% overall), 61% canceled (vs 42%), up to 180 identical rows. removing them changes the cancel rate from 41.7% to 30.1%, so results describe unique bookings, not rooms

    12. Babies 9 and 10 (with 1-2 adults in a standard room) are impossible, set to missing. 1 and 2 babies are kept (rare but real). Babies stays separate from Children: a child adds about €26 per night, a baby adds nothing, and bookings with babies cancel half as often (17% vs 30%)

    13. ADR 5,400 (room A, 1 night, March, max of every other booking is €510) is a typo, set to missing. regression drops this row automatically. realistic high prices (€510, €451 ...) are kept

    14. ArrivalDateWeekNumber is dropped from the clean data: it repeats the arrival date and is usually 1 higher than the real calendar week

    15. all 231 zero-night bookings have ADR = 0 (ADR is per night, so there is no real price). they are kept, but the regression task should drop them

    16. leakage evidence: ReservationStatus matches IsCanceled 100% (every Check-Out = 0, every Canceled / No-Show = 1). AssignedRoomType differs from the reserved room in 11% of bookings, and those cancel only 5.3% (vs 33.2%), because the room is changed at check-in, which canceled bookings never reach
    


##

## Current preparation protocol

This section supersedes earlier provisional preprocessing notes. The authoritative flow reads raw H2, checks the source schema, normalizes missing markers, removes known zero-guest rows, and removes exact full-row duplicates. Deduplication reduces repeated-record weighting and is a team modeling choice; identical source records may represent real repeated bookings, so results describe the deduplicated population. Different outcomes are never collapsed merely because their predictor values match. ADR extremes are retained because no verified target-based exclusion rule has been established.

Cleaning retains 53,274 rows: 79,330 original rows minus 167 known zero-guest rows and 25,889 duplicate rows among the remainder. Row IDs and source-file SHA-256 are recorded. The fixed-seed grouped random split contains 31,921 training rows, 10,650 validation rows and 10,703 test rows. The requested 60/20/20 fractions are fractions of groups. Groups use the 20 approved booking-time source inputs, excluding outcomes; matching inputs remain together even with distinct outcomes. This is not customer-level grouping or future-period validation. Earlier exploratory work inspected the full dataset; the test partition is reserved from this point onward and is not evaluated by preparation commands.

Prediction is assumed at booking creation. Supervised inputs are lead time; arrival date (year plus engineered month/weekday terms); booked stay and guest counts; meal, country, market segment, distribution channel, reserved room, agent, customer type; company presence; and previous-booking history assumed available before the current booking. The source is not a sequence of historical booking snapshots, so that availability assumption remains a limitation.

Both ADR and IsCanceled are excluded from predictors. ReservationStatus, ReservationStatusDate, AssignedRoomType and BookingChanges are excluded as final/lifecycle information. DaysInWaitingList, RequiredCarParkingSpaces, TotalOfSpecialRequests and DepositType are excluded conservatively until availability at booking creation is justified. ArrivalDateWeekNumber is omitted as redundant. ADR is the regression target; IsCanceled is the classification target. Clustering uses only lead time, total nights, total guests, company presence, repeated-guest status, family bookings, previous-booking history (as yes/no flags), meal, market segment, customer type and reserved room type, with no supplied outcome.

Numerical median imputation and optional standard scaling are fitted only on training data. Categories use a Missing token and one-hot encoding, with fixed initial min_frequency=5 and max_categories=50 settings learned on training rows; unseen categories are ignored during transform. Month uses sine/cosine terms (regression and classification; clustering does not use month). Entire preprocessing/model pipelines must be fitted independently in each GroupKFold training fold. No target encoding is used. Sparse outputs are supplied to the model owners. In clustering, the one-hot category columns are multiplied by 0.25 (see the Clustering section).

Preparation, preprocessing checks, and training-only EDA are runnable from main.py. Baseline experiments, performance metrics, remaining-milestone plans and the final progress report remain to be completed by the team.



## Update: final cleaning and per-task preprocessing

This section updates the preparation protocol above. Full details: `docs/Summarize_Cleaning_data.md`.

Cleaning now also sets impossible values to missing (Babies > 2: 2 bookings; ADR > 1000: 1 booking), drops ArrivalDateWeekNumber and adds real dates (ReservationStatusDate, new ArrivalDate). Only the wrong value becomes missing; the booking is kept, and pipelines impute it from training rows. A booking with a missing target is dropped for that task only. The official clean dataset (53,274 rows) is saved by `python main.py prepare` to `data/cleaned/H2_cleaned.csv` and can be loaded with `load_clean()`.

Because the split groups bookings by their input values, the Babies fix changed the split to 31,965 training, 10,689 validation and 10,620 test rows. Everyone must rerun `python main.py prepare` and retrain.

Preprocessing is now one file per task: shared pieces in `src/preprocessing/common.py`, and `src/regression/preprocessing.py`, `src/classification/preprocessing.py`, `src/clustering/preprocessing.py`. `make_preprocessor(task)` works as before, and regression and classification preprocessing are unchanged.

Clustering preprocessing: LeadTime, Total_Stay_Nights and Total_Guests are log1p-transformed then scaled (long right tails); yes/no flags (IsRepeatedGuest, Has_Company, Is_Family, Has_Prev_Cancellation, Has_Prev_Booking) stay 0/1 and are not scaled, so a rare flag cannot dominate the distance; previous cancellation/booking counts are turned into flags because they are 97-98% zeros with values up to 21 and 72; categories under 0.5% of bookings are grouped, and their one-hot columns are multiplied by 0.25; month is not used. The Clustering section below explains the last two choices.


## Clustering: K-Means, GMM and Agglomerative (baseline vs tuned)

**Final model: K-Means with 3 clusters** (Solo travellers, Early planners, Last-minute short stays). It has the best silhouette among the models that stay stable when the rows are shuffled.

### How to run

Run `python main.py prepare` first, then everything in one command:

```
python -m src.clustering.run_all
```

or step by step (each baseline before its tuned file):

```
python -m src.clustering.kmeans_baseline
python -m src.clustering.kmeans_tuned
python -m src.clustering.gmm_baseline
python -m src.clustering.gmm_tuned
python -m src.clustering.agglomerative_baseline
python -m src.clustering.agglomerative_tuned
python -m src.clustering.compare_models
python -m src.inference.clustering
```

The last command shows the segment of one example booking, using the saved K-Means model
(`src/inference/clustering.py`, which the app uses).

### Features and preprocessing

| Features | Preparation |
|---|---|
| Lead time, total nights, total guests | Fill missing with the median, log1p (long right tails), standard scaling |
| Repeated guest, has company, family, previous cancellation, previous booking | Yes/no flags, kept as 0/1 and not scaled |
| Meal, market segment, customer type, reserved room type | One-hot encoding, categories under 0.5% grouped, then multiplied by 0.25 |

This gives 30 columns. Two choices changed from the earlier version:

1. **Month was removed.** It spread the bookings around a circle and blurred the groups.
2. **Category columns count less (x0.25).** At full weight, more than 20 one-hot columns hid the booking behaviour (lead time, nights, guests).

| Tuned K-Means, k = 3 | Earlier preprocessing | Final preprocessing |
|---|---|---|
| Silhouette | 0.150 | 0.301 |
| Davies-Bouldin | 2.02 | 1.33 |
| Silhouette, measured on the earlier features | 0.150 | 0.160 |
| Davies-Bouldin, measured on the earlier features | 2.02 | 2.07 |

**How to read this:** silhouette depends on the features used to measure distance. Most of the gain comes from month and categories counting less in the distance. When both versions are measured on the same earlier features, the results are close. We prefer the final version because its groups follow booking behaviour, and not because the improvement is as large as 0.150 to 0.301 suggests.

We chose these settings in a separate exploratory run of 60 preprocessing combinations, scored on validation only. Its script is not in the repository. Quantile scaling scored higher (silhouette about 0.48), but we rejected it: 99% of its smallest cluster was simply bookings with a lead time of 0 days.

### Setup

1. Preprocessing and models are fitted on the training split (31,965 bookings) and scored on the validation split (10,689 bookings). The test split is not used.
2. **Tuning method:** full grid search, which tries every setting. The search spaces are small (36 to 216 settings), so there is no need to sample them.
3. **Selection rule**, using no target: every cluster holds at least 5% of bookings, stability (ARI) is at least 0.90, and k is at least 3, because k = 2 is too general to describe customers. The best validation silhouette wins, and ties go to the lower Davies-Bouldin.
4. **Stability (ARI):** we label the validation bookings with the model trained on train, then with a new model fitted on validation, and compare the two. 1 means the same groups, 0 means no better than chance.
5. **Shuffle check:** the winner must also keep ARI at 0.90 or more in all 10 random row orders. If it fails, the next best setting is checked. We added this because some settings passed with one row order and failed with others.

| Model | Baseline | Search space | Settings |
|---|---|---|---|
| K-Means | k = 8, k-means++, 1 start | k 2-10; init: k-means++, random; n_init: 10, 30 | 36 |
| GMM | k = 8, full covariance, kmeans start, 1 start, reg_covar 0.0001 | k 2-10; covariance: full, tied, diag, spherical; init: kmeans, k-means++ (10 starts); reg_covar: 0.0001, 0.01, 0.1 | 216 |
| Agglomerative | k = 2, ward, euclidean | k 2-10; linkage: ward, average, complete; distance: euclidean, manhattan, cosine; ward with 5, 10 or 20 nearest neighbours | 90 |

Baselines are the scikit-learn defaults, except that GMM uses k = 8 like K-Means, because its default of 1 component is not a clustering, and reg_covar = 0.0001 (the default 0.000001 can fail on the many 0/1 columns). `reg_covar` adds a little width to each Gaussian; with many 0/1 columns the Gaussians otherwise become very thin and overlap. Agglomerative is too slow on all rows, so it uses a fixed random sample of 5,000 training bookings. The nearest-neighbour versions use all training rows.

### Results (validation)

| Model | Version | k | Silhouette (higher is better) | Davies-Bouldin (lower is better) | Stability ARI | Shuffles passed | Smallest cluster |
|---|---|---|---|---|---|---|---|
| **K-Means** | Baseline | 8 | 0.262 | 1.15 | 0.61 | - | 5% |
| **K-Means** | **Tuned** | **3** | **0.301** | **1.33** | **0.99** | **10/10** | **18%** |
| GMM | Baseline | 8 | 0.035 | 5.01 | 0.63 | - | 3% |
| GMM | Tuned (tied covariance, reg_covar 0.1) | 3 | 0.273 | 1.32 | 0.95 | 10/10 | 10% |
| Agglomerative | Baseline | 2 | 0.310 | 1.38 | 0.61 | - | 37% |
| Agglomerative | Tuned (complete linkage, cosine) | 3 | 0.281 | 1.37 | 0.95 | 10/10 | 19% |

The shuffle check is only run on tuned models. All three tuned models pass the selection rule and all 10 shuffles. The full table is in `outputs/clustering/tables/clustering_comparison.csv`.

### Choosing the number of clusters (K-Means)

Silhouette, Davies-Bouldin and smallest cluster are for the best setting at each k. Stability is the range over the four settings tried (init and n_init).

| k | Silhouette | Davies-Bouldin | Stability ARI | Smallest cluster |
|---|---|---|---|---|
| 2 | 0.332 | 1.31 | 0.99 | 31% |
| **3** | **0.301** | **1.33** | **0.99** | **18%** |
| 4 | 0.286 | 1.33 | 0.36-0.99 | 15% |
| 5 | 0.250 | 1.26 | 0.97-0.99 | 14% |
| 6 | 0.266 | 1.17 | 0.58-0.59 | 9% |
| 7 | 0.283 | 1.12 | 0.48-0.99 | 9% |
| 8 | 0.279 | 1.08 | 0.87-0.99 | 7% |
| 9 | 0.285 | 1.14 | 0.86-0.99 | 6% |
| 10 | 0.284 | 1.16 | 0.75-0.93 | 5% |

### Observations

1. **K-Means:** k = 3 has the best silhouette of the allowed values. All four settings at k = 3 give almost the same result (silhouette 0.301, ARI 0.99), so it does not depend on lucky starting centres.
2. **More starts matter for larger k.** At k = 7, 10 starts give an ARI of 0.72 or 0.48, but 30 starts give 0.99.
3. **Davies-Bouldin prefers more clusters** (lowest at k = 8, about 1.08). That is why tuned K-Means has a worse Davies-Bouldin than its baseline (1.33 against 1.15). We follow silhouette and stability, and the baseline is not stable (ARI 0.61).
4. **GMM:** adding `reg_covar` to the search raised the tuned silhouette from 0.179 to 0.273 (Davies-Bouldin 1.50 to 1.32) at the same k, with stability 0.95 and 10/10 shuffles. Two spherical settings had a higher silhouette (0.328), but passed only 8 and 9 of the 10 shuffles, so they were rejected. Its groups are uneven: one holds 74% of bookings.
5. **Agglomerative needed a fix for row order.** Many bookings have identical features, so the order of the rows decided which ones merge first, and the tree changed when the rows were shuffled (before the fix, the best setting failed all 10 shuffles). The rows are now sorted into one fixed order before the tree is built, so the result no longer depends on the row order (checked by a test). The tuned model (complete linkage, cosine distance, k = 3) now passes the rule and all 10 shuffles. Its tuned silhouette (0.281) is lower than its baseline (0.310) because the baseline has k = 2, which our rule does not allow, and the baseline is not stable (ARI 0.61).
6. **The clusters overlap.** A silhouette of 0.30 is modest. Booking types blend into each other, so the segments are useful descriptions, not strict categories.

### What the K-Means clusters mean (train + validation, 42,654 bookings)

ADR and IsCanceled were NOT used to build the clusters. They are only shown afterwards, to describe the groups.

| Segment | Share | Lead time (days) | Nights | Adults | Children | Repeat guest | Company | ADR after (€) | Cancel rate after |
|---|---|---|---|---|---|---|---|---|---|
| Solo travellers | 18% | 47 | 2.3 | 1.0 | 0.00 | 12% | 23% | 93 | 21% |
| Early planners | 55% | 112 | 4.1 | 2.1 | 0.15 | 0% | 1% | 114 | 37% |
| Last-minute short stays | 26% | 28 | 1.8 | 2.1 | 0.18 | 3% | 3% | 119 | 23% |

1. **Solo travellers** are almost always one adult. They include the most repeat guests and company bookings, and pay the lowest price.
2. **Early planners** are the largest group. They book almost 4 months ahead, stay the longest and cancel the most (37%).
3. **Last-minute short stays** are mostly two adults who stay less than 2 nights. Half of them book 12 days ahead or less; a few early bookings raise the average to 28.
4. Cancellation differs clearly between the groups (chi-square test, p < 0.001), although it was not used to build them. With this many bookings even small differences are significant, so the rates matter more than the p-value.
5. The earlier version had a Families group. The final version does not, because families are now spread over the last two groups.

**GMM finds different groups:** same-week bookings (16%, lead time 4 days, cancel rate 11%, more company and repeat guests), families (10%, 1.34 children, average price €150) and all other bookings (74%, cancel rate 34%).

**Agglomerative finds groups close to K-Means:** long-stay planners (53%, lead time 104 days, 4.3 nights, cancel rate 35%), short stays (28%, 47 days, 1.6 nights, cancel rate 27%) and solo travellers (19%, one adult, more company and repeat guests, €92, cancel rate 21%).

### Leakage check

1. Clustering does not use ADR, IsCanceled, ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, or the Country, Agent and Company IDs. Only "has a company: yes/no" is used.
2. `tests/test_clustering_models.py` checks this automatically.
3. No target is used to choose the features, the settings or the final model, and the test split is never read.

### Figures and files

1. **Choosing k:** `outputs/clustering/figures/kmeans_k_selection.png`, `gmm_k_selection.png`, `agglomerative_k_selection.png`.
2. **2D PCA views:** `kmeans_pca.png`, `gmm_pca.png`, `agglomerative_pca.png`. The two components keep 73% of the variance, so groups can look more mixed than they are.
3. **Dendrogram:** `agglomerative_dendrogram.png`, drawn on 1,000 random training bookings.
4. **Tables** in `outputs/clustering/tables/`: for each model, all settings (`_search.csv`), baseline against tuned (`_baseline_vs_tuned.csv`) and cluster averages (`_profiles.csv`, `_baseline_profiles.csv`).
5. **Saved models:** `artifacts/clustering/kmeans.joblib`, `gmm.joblib` and `agglomerative.joblib` (tuned) and `*_baseline.joblib`. They are not in Git, so run the commands above to create them. The app should use `kmeans.joblib` through `src/inference/clustering.py`.
6. **All diagrams together:** `notebooks/clustering.ipynb` (supplementary).
