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

Both ADR and IsCanceled are excluded from predictors. ReservationStatus, ReservationStatusDate, AssignedRoomType and BookingChanges are excluded as final/lifecycle information. DaysInWaitingList, RequiredCarParkingSpaces, TotalOfSpecialRequests and DepositType are excluded conservatively until availability at booking creation is justified. ArrivalDateWeekNumber is omitted as redundant. ADR is the regression target; IsCanceled is the classification target. Clustering uses only lead time, total nights, total guests, company presence, repeated-guest status, cyclical month, meal, market segment, customer type and reserved room type, with no supplied outcome.

Numerical median imputation and optional standard scaling are fitted only on training data. Categories use a Missing token and one-hot encoding, with fixed initial min_frequency=5 and max_categories=50 settings learned on training rows; unseen categories are ignored during transform. Month uses sine/cosine terms. Entire preprocessing/model pipelines must be fitted independently in each GroupKFold training fold. No target encoding is used. Sparse outputs are supplied to the model owners. Clustering's categorical/numerical distance weighting remains a baseline choice to assess.

Preparation, preprocessing checks, and training-only EDA are runnable from main.py. Baseline experiments, performance metrics, remaining-milestone plans and the final progress report remain to be completed by the team.



## Update: final cleaning and per-task preprocessing

This section updates the preparation protocol above. Full details: `docs/Summarize_Cleaning_data.md`.

Cleaning now also sets impossible values to missing (Babies > 2: 2 bookings; ADR > 1000: 1 booking), drops ArrivalDateWeekNumber and adds real dates (ReservationStatusDate, new ArrivalDate). Only the wrong value becomes missing; the booking is kept, and pipelines impute it from training rows. A booking with a missing target is dropped for that task only. The official clean dataset (53,274 rows) is saved by `python main.py prepare` to `data/cleaned/H2_cleaned.csv` and can be loaded with `load_clean()`.

Because the split groups bookings by their input values, the Babies fix changed the split to 31,965 training, 10,689 validation and 10,620 test rows. Everyone must rerun `python main.py prepare` and retrain.

Preprocessing is now one file per task: shared pieces in `src/preprocessing/common.py`, and `src/regression/preprocessing.py`, `src/classification/preprocessing.py`, `src/clustering/preprocessing.py`. `make_preprocessor(task)` works as before, and regression and classification preprocessing are unchanged.

Clustering preprocessing: LeadTime, Total_Stay_Nights and Total_Guests are log1p-transformed then scaled (long right tails); yes/no flags (IsRepeatedGuest, Has_Company, Is_Family, Has_Prev_Cancellation, Has_Prev_Booking) stay 0/1 and are not scaled, so a rare flag cannot dominate the distance; previous cancellation/booking counts are turned into flags because they are 97-98% zeros with values up to 21 and 72; categories under 0.5% of bookings are grouped. With these changes no cluster is smaller than 8% of bookings, while the earlier preprocessing created clusters of 0.2%.


## K-Means clustering: observations (baseline vs tuned)

Code: `src/clustering/kmeans.py`. Run with `python -m src.clustering.kmeans` (after `python main.py prepare`).

### Setup
    1. Preprocessing and K-Means are fitted on the training split only (31,965 bookings). Scores are computed on the validation split (10,689 bookings). The test split is not used.

    2. Baseline = scikit-learn defaults: k = 8, init = k-means++, n_init = 1.

    3. Grid search over 36 settings: n_clusters 2 to 10, init (k-means++, random), n_init (10, 30).

    4. Selection rule (unsupervised scores only): every cluster must hold at least 5% of bookings, stability (ARI) must be at least 0.90, and k must be at least 3. Among the settings that pass, the best validation silhouette wins (ties broken by lower Davies-Bouldin). 9 of the 36 settings passed.

    5. Stability = we label the validation bookings with the model trained on train, then fit a new K-Means on validation and label them again. ARI measures how much the two labelings agree (1 = same groups, 0 = no better than chance).

### Results (validation)

| | Baseline | Tuned |
|---|---|---|
| Settings | k=8, k-means++, n_init=1 | k=3, k-means++, n_init=30 |
| Silhouette (higher is better) | 0.117 | 0.150 |
| Davies-Bouldin (lower is better) | 1.92 | 2.02 |
| Stability ARI (higher is better) | 0.58 | 0.98 |
| Smallest cluster | 9% | 17% |

### Observations
    1. Silhouette is highest at k = 2 (0.199) and drops as k grows. From k = 5 onward it stays around 0.12. All silhouette values are low, so the clusters overlap. This is expected for booking data, because booking types blend into each other instead of forming clearly separate groups.

    2. k = 2 only separates early bookings from last-minute bookings. k = 3 keeps that split and adds a clear family group. It costs about 0.05 silhouette but is just as stable, so we chose k = 3 because it is more useful to describe.

    3. Only k = 2 and k = 3 are stable in every setting (ARI 0.97 or higher). For k = 4 and above, the groups often change when the model is refitted (ARI as low as 0.44), so those clusters are not reliable. The baseline (k = 8, one run) has ARI 0.58.

    4. init and n_init make no difference at k = 3: all four settings give the same silhouette (0.1495). They matter for larger k. For example, at k = 4, random init with n_init = 10 gives ARI 0.44, but with n_init = 30 it gives 0.98. Running K-Means more times gives a more reliable result.

    5. Davies-Bouldin does not agree with silhouette. It is best at k = 10 (1.83), and it got slightly worse from the baseline to the tuned model (1.92 to 2.02). We did not follow Davies-Bouldin, because the settings it prefers (k = 8 to 10) are unstable or have small clusters (k = 10: ARI 0.52, smallest cluster 6%).

    6. The 2D PCA plot (`outputs/figures/kmeans_pca.png`) explains only 43% of the variance (PC1 27%, PC2 16%), so the clusters look more mixed in the plot than they are in the full feature space.

### What the 3 clusters mean (train + validation)

ADR and IsCanceled were NOT used to build the clusters. They are only shown afterwards, to describe the groups.

| Cluster | Share | Lead time (days) | Nights | Adults | Children | Repeat guest | Company | Top room | ADR after (€) | Cancel rate after |
|---|---|---|---|---|---|---|---|---|---|---|
| 0: Families | 17% | 89 | 3.5 | 2.5 | 0.70 | 0% | 0% | D | 155 | 36% |
| 1: Planned leisure | 56% | 105 | 3.7 | 1.9 | 0.02 | 0% | 1% | A | 103 | 35% |
| 2: Last-minute / business | 27% | 12 | 1.7 | 1.5 | 0.02 | 11% | 17% | A | 100 | 16% |

    7. Lead time is the main thing that splits the bookings: cluster 2 books about 12 days ahead, while clusters 0 and 1 book about 3 months ahead.

    8. Families book bigger rooms (room D) and pay the highest price (about €155 a night). Price was not used for clustering, so this difference comes from the booking details themselves.

    9. Last-minute / business bookings cancel about half as often (16%) as the other two groups (35-36%). Cancellation was not used to build the clusters, so this is a real pattern the clusters found on their own.

    10. Leakage check: the clustering does not use ADR, IsCanceled, ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList, Country, Agent or Company IDs. `tests/test_kmeans.py` checks this automatically.

    11. Outputs: `outputs/tables/kmeans_search.csv` (all 36 settings), `kmeans_baseline_vs_tuned.csv`, `kmeans_profiles.csv`, `outputs/figures/kmeans_k_selection.png`, `kmeans_pca.png`. The final pipeline is saved to `artifacts/kmeans_pipeline.joblib` for the app (not in Git, regenerate it by running the script).
