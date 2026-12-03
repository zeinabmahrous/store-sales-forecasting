# Store Sales - Exploratory Data Analysis

_Generated automatically from `Data/Processed` - 2013-01-01 to 2017-08-15. Every number is computed from the data._

## Executive summary

- **Sales trend, growth & decomposition:** Chain sales grew 27.2% per year over 2013-2016 (like-for-like stores: 23.1%), so roughly 4.0 percentage points per year come from new stores rather than organic growth.
- **Seasonality (weekday / month / payday):** Weekend days sell 40.9% more than weekdays; strongest day is Sun (1.31x), weakest is Thu (0.79x).
- **Product families:** 6 of 33 families generate 80% of sales; the top 3 (GROCERY I, BEVERAGES, PRODUCE) alone are 63.6%. Forecast accuracy on the big families dominates any volume-weighted metric.
- **Demand patterns & forecastability:** 15.0% of series are intermittent or lumpy, yet they hold only 0.0% of sales volume; smooth series are 64.8% of series but 96.8% of volume.
- **Stores:** Store #44 is the largest (46,869/day), 10x the smallest; the top 10 stores generate 37.6% of sales.
- **Promotions:** On promotion days a series sells 7.9% more than on non-promotion days of the same store x family x month (95% CI 7.4% to 8.4%), after removing weekday effects. 27.9% of rows after 2014-04-01 carry a promotion.
- **Holidays & events:** Largest positive event: Dia del Trabajo (51.2%); largest drop: Dia de la Madre (-23.8%) vs a normal same-weekday baseline.
- **Oil price (macro):** Level correlation is -0.61 but it is mostly two opposite trends; on a YoY basis it is -0.15, and on detrended daily data the strongest link is only 0.10 (lag 29d).
- **Transactions & basket size:** Same-day transactions explain sales very well (within-store r = 0.59) - but they are NOT known for the test period. At lag 16 the correlation falls to 0.04; the best usable lag (>=16) is 28 days (r = 0.37).
- **Autocorrelation & lag structure:** Chain sales are strongly weekly (ACF lag 7 = 0.73, lag 14 = 0.75). Across series the best lag usable at a 16-day horizon is 21 days (r = 0.69); same-weekday-last-year (364) gives 0.29.
- **Naive baselines (the score to beat):** On the last 16 days of train (2017-07-31 to 2017-08-15) the best naive method is 'Level x weekday index' with RMSLE 0.519 (worst: 0.947). Any ML model that does not beat this on the same window adds no value.
- **Anomalies, outages & closures:** 205 days deviate by more than 3.5 robust sigma from the expected level; the most extreme are 2016-04-18 (+83%), 2016-04-21 (+78%), 2014-07-01 (+77%), 2016-04-19 (+71%). Review them against known events before deciding to clip or flag.
- **Test window preview:** Sanity projection: last-year same-weekday sales x YoY factor 1.128 = 12.8M for the whole window. The sum of your final predictions should land within a few percent of it - a large gap means a bug or an unexplained shift.
- **Feature relationships:** Within-series, the strongest linear/rank links to sales are days_since_open (+0.37), dcoilwtico (-0.29), log_promo (+0.24), is_weekend (+0.21).

## Watch-outs

- 7 families are zero on >50% of trading days (BABY CARE, BOOKS, HOME APPLIANCES, LADIESWEAR, MAGAZINES...): treat as sparse/intermittent demand.
- 43 series have not sold for 60+ days at the end of train and 53 never sold at all: predict 0 for them by rule instead of letting a model guess.
- 6 of 53 stores with full history are shrinking vs last year (#2, #16, #13, #36...) - watch for level shifts.
- This is an association, not causality: promotions are targeted at items/days with expected demand, so the true causal lift is probably smaller.
- 1,611 rows have >200 items on promotion (mostly store(s) #49, #8, #44) - extreme values, consider capping or clipping.
- 6 store(s) had an outage of 7+ consecutive zero-sales days (longest: store #18, 110 days) - likely renovation/closure. Mask these days in the training loss rather than learning zeros.

## Modelling implications

1. **Target & loss.** Model `log1p(sales)` (or Tweedie/Poisson loss) - the metric is RMSLE-style and sales are heavily skewed. Exclude `is_pre_opening` rows; mask `zero_sales_store_day` rows in the loss.
2. **Calendar.** Add day-of-week (peak Sun, weekend lift 40.9%), month/December, and day-of-month 1-3 (lift 22.0%). Drop `is_payday_candidate` unless validation says otherwise. Interactions family x weekday are worth testing.
3. **Lag features.** Use lags/rolling means that respect the 16-day horizon: best usable lag = 21d; prefer multiples of 7 (21, 28, 35, 42) and rolling means shifted by >= 16. Test lag 364 for annual seasonality.
4. **Transactions.** Same-day r = 0.59 cannot be used; lagged versions retain r = 0.04 (lag 16). Keep `trx_lag_*` features as NaN-able inputs; compare against sales lags.
5. **Sparse series.** 15.0% of series are intermittent/lumpy (only 0.0% of volume). Predict 0 for the 43 dormant series by rule; use one global model with store/family categoricals rather than one local model per series.
6. **Promotions.** Uplift ~7.9%, family-specific and saturating. Use `log1p(onpromotion)` x family, restrict training signal to dates >= 2014-04-01 (or keep `promo_data_available`), cap extreme values.
7. **Holidays.** Use the store-level flags from notebook 01 (national/regional/local) plus named-event indicators for the few events with large effects (Christmas window, New Year, Black Friday/Cyber Monday, Mother's Day, earthquake).
8. **Oil.** Weak short-term signal (max |r| = 0.10); keep as low-priority feature.
9. **Validation.** Use time-based folds ending at the last 16-day window (and 1-2 earlier windows incl. a December one). Beat the naive RMSLE of 0.519 ('Level x weekday index') and check the aggregate against the sanity projection.

---

## Detailed findings

### 1. Data scope & health

- Section failed: ValueError: The number of FixedLocator locations (27), usually from a call to set_ticks, does not match the number of labels (54).

### 2. Sales trend, growth & decomposition

- Chain sales grew 27.2% per year over 2013-2016 (like-for-like stores: 23.1%), so roughly 4.0 percentage points per year come from new stores rather than organic growth.
- Latest same-period growth (Jan 1 - Aug 15): all stores 10.0%, like-for-like 8.4%.
- Trend strength = 0.92, weekly seasonality strength = 0.75 (0 = none, 1 = fully deterministic). Both are strong: lag/seasonal features will carry most of the signal.

![trend__daily_trend](figures/trend__daily_trend.png)

![trend__growth](figures/trend__growth.png)

![trend__decomposition](figures/trend__decomposition.png)

### 3. Seasonality (weekday / month / payday)

- Weekend days sell 40.9% more than weekdays; strongest day is Sun (1.31x), weakest is Thu (0.79x).
- December runs 22.5% above the yearly mean - the single biggest seasonal peak.
- Days 1-3 of the month sell 22.0% more than days 4-27, while the 15th / month-end candidates show 0.7% vs other days. The 'payday on 15th/last day' hypothesis is NOT supported; the effect sits at the start of the month.
- LIQUOR,WINE,BEER has the most distinct weekly profile -> weekday interactions with family matter (use family x dayofweek features or per-family models).

![seasonality__dow_month_dom](figures/seasonality__dow_month_dom.png)

![seasonality__heatmaps](figures/seasonality__heatmaps.png)

### 4. Product families

- 6 of 33 families generate 80% of sales; the top 3 (GROCERY I, BEVERAGES, PRODUCE) alone are 63.6%. Forecast accuracy on the big families dominates any volume-weighted metric.
- Fastest-growing family BABY CARE (188.9% CAGR 2014-2016); weakest HOME APPLIANCES (-15.5%) vs chain 17.4%.
- **Warning:** 7 families are zero on >50% of trading days (BABY CARE, BOOKS, HOME APPLIANCES, LADIESWEAR, MAGAZINES...): treat as sparse/intermittent demand.

![families__pareto_mix](figures/families__pareto_mix.png)

![families__growth_sparsity](figures/families__growth_sparsity.png)

### 5. Demand patterns & forecastability

- 15.0% of series are intermittent or lumpy, yet they hold only 0.0% of sales volume; smooth series are 64.8% of series but 96.8% of volume.
- **Warning:** 43 series have not sold for 60+ days at the end of train and 53 never sold at all: predict 0 for them by rule instead of letting a model guess.

![intermittency__classification](figures/intermittency__classification.png)

![intermittency__by_family](figures/intermittency__by_family.png)

### 6. Stores

- Store #44 is the largest (46,869/day), 10x the smallest; the top 10 stores generate 37.6% of sales.
- Type A contributes 32.8% of sales.
- **Warning:** 6 of 53 stores with full history are shrinking vs last year (#2, #16, #13, #36...) - watch for level shifts.

![stores__size_type_cluster](figures/stores__size_type_cluster.png)

![stores__basket](figures/stores__basket.png)

![stores__store_family_fingerprint](figures/stores__store_family_fingerprint.png)

![stores__store_growth](figures/stores__store_growth.png)

### 7. Promotions

- On promotion days a series sells 7.9% more than on non-promotion days of the same store x family x month (95% CI 7.4% to 8.4%), after removing weekday effects. 27.9% of rows after 2014-04-01 carry a promotion.
- Strongest uplift: SCHOOL AND OFFICE SUPPLIES (133.0%); weakest: LADIESWEAR (-4.7%). The effect is family-specific -> let the model interact onpromotion with family.
- Dose-response: 1 items -> -0%, 2-3 items -> +0%, 4-6 items -> +1%, 7-10 items -> +0%, 11-20 items -> +5%, 21+ items -> +30%. Use log1p(onpromotion) rather than the raw count.
- **Warning:** This is an association, not causality: promotions are targeted at items/days with expected demand, so the true causal lift is probably smaller.
- **Warning:** 1,611 rows have >200 items on promotion (mostly store(s) #49, #8, #44) - extreme values, consider capping or clipping.

![promotions__coverage_uplift](figures/promotions__coverage_uplift.png)

![promotions__by_family](figures/promotions__by_family.png)

### 8. Holidays & events

- Largest positive event: Dia del Trabajo (51.2%); largest drop: Dia de la Madre (-23.8%) vs a normal same-weekday baseline.
- A plain national 'Holiday' day moves chain sales by 16.3% - a material effect.
- Store-level effect vs own baseline: Holiday moved away -5.6%, Normal day +0.0%, Local day off +0.6%, National day off +9.3%, Regional day off +16.5%.

![holidays__chain_events](figures/holidays__chain_events.png)

![holidays__store_scope](figures/holidays__store_scope.png)

### 9. Oil price (macro)

- Level correlation is -0.61 but it is mostly two opposite trends; on a YoY basis it is -0.15, and on detrended daily data the strongest link is only 0.10 (lag 29d).
- Oil is a slow macro variable, not a daily driver: keep it as a low-priority feature (trees can ignore it) and check importance.

![oil__oil_relationships](figures/oil__oil_relationships.png)

### 10. Transactions & basket size

- Same-day transactions explain sales very well (within-store r = 0.59) - but they are NOT known for the test period. At lag 16 the correlation falls to 0.04; the best usable lag (>=16) is 28 days (r = 0.37).
- Lags that are multiples of 7 beat the others (weekly pattern): use lag 21/28/35 rather than 16-20. Sales' own lag-16 correlation is 0.45, so transaction lags add information only if they beat that.
- Basket value (sales per transaction) changed 5.1% over the last 12 months: part of growth is basket size/prices, not traffic.

![transactions__transactions](figures/transactions__transactions.png)

### 11. Autocorrelation & lag structure

- Chain sales are strongly weekly (ACF lag 7 = 0.73, lag 14 = 0.75). Across series the best lag usable at a 16-day horizon is 21 days (r = 0.69); same-weekday-last-year (364) gives 0.29.
- Build features from lags 21/28/35/42 + rolling means shifted by >= 16 days, and add lag 364 if the validation score improves (it costs one year of history).

![lags__acf_lags](figures/lags__acf_lags.png)

### 12. Naive baselines (the score to beat)

- On the last 16 days of train (2017-07-31 to 2017-08-15) the best naive method is 'Level x weekday index' with RMSLE 0.519 (worst: 0.947). Any ML model that does not beat this on the same window adds no value.
- The hardest family for baselines is SCHOOL AND OFFICE SUPPLIES (RMSLE 1.64): usually sparse/intermittent demand where RMSLE is driven by zeros.

![baselines__baselines](figures/baselines__baselines.png)

### 13. Anomalies, outages & closures

- 205 days deviate by more than 3.5 robust sigma from the expected level; the most extreme are 2016-04-18 (+83%), 2016-04-21 (+78%), 2014-07-01 (+77%), 2016-04-19 (+71%). Review them against known events before deciding to clip or flag.
- **Warning:** 6 store(s) had an outage of 7+ consecutive zero-sales days (longest: store #18, 110 days) - likely renovation/closure. Mask these days in the training loss rather than learning zeros.

![anomalies__anomalies](figures/anomalies__anomalies.png)

### 14. Test window preview

- The test window is 16 days (2017-08-16 to 2017-08-31, starts on a Wed); 1 day(s) carry a holiday flag in at least one store.
- Sanity projection: last-year same-weekday sales x YoY factor 1.128 = 12.8M for the whole window. The sum of your final predictions should land within a few percent of it - a large gap means a bug or an unexplained shift.
- Promotion level: 44.1% of test rows on promo vs 43.8% in the last 16 train days (KS = 0.03). Distribution is stable.

![test_preview__test_preview](figures/test_preview__test_preview.png)

### 15. Feature relationships

- Within-series, the strongest linear/rank links to sales are days_since_open (+0.37), dcoilwtico (-0.29), log_promo (+0.24), is_weekend (+0.21).
- 8 feature pairs have |corr| > 0.9 (e.g. trx_lag_16 / trx_roll7_mean_lag16): harmless for trees, but drop duplicates for linear/NN models.

![correlation__correlation](figures/correlation__correlation.png)

---

## Method notes

- Demand statistics use only trading rows (`use_for_training`) outside closed store-days (`zero_sales_store_day`).
- Chain totals include all rows (they are real revenue); Jan 1 is excluded from seasonality baselines (closure).
- Event effects are measured against the median of the same weekday 1-3 weeks before and after (removes trend and weekday).
- Promotion uplift compares promo and non-promo days inside the same store x family x month after removing weekday effects; it is an association, not a causal estimate.
- Same-day transactions and oil values are for understanding only; they are not available at forecast time.
