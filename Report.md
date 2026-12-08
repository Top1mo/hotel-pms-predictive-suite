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