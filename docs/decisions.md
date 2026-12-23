# Freight rate prediction decisions

> Steps 0 through 11 record the original model. See the price level revision below for the current model. September and October are no longer an untouched test.


## Phase 0 | Source requirements

**What and how.** Read the complete assessment PDF, README, scorer and dependency list. Checked all four supplied CSV paths and their headers. All sources were present and readable.

**Why.** The PDF defines submission. The README explains setup and the scorer defines the exact file checks. The sources agree. Neither the PDF nor the README states an AI tool policy or authorizes external data. Use the supplied files only.

**Result.** Train and validate on the labeled development data. Explore, clean, engineer features and model every validation load. Deliver an accessible GitHub repository with code, dependencies and run instructions, the two-column prediction CSV, and a PDF or DOCX report with the split and fixed December chart. Repository publication remains separate from the local deliverables.

**Scorer contract.** The root CSV must have `load_id,predicted_rate` in that order and one finite, positive prediction for each of 12,000 expected IDs from TE-000001 to TE-012000. The December CSV keeps `pickup,delivery,distance,equipment,weight,date,predicted_rate` with one row per calendar day of December 2025 and finite, positive predictions. It checks Lexington to Fort Wayne, 360 miles, Dry Van and 32,000 lb. It sorts by date for the chart and plots dollars in `scorer_results/candidate_december.png`. It checks structure and creates the chart. Spotter calculates final validation accuracy after submission. No model accuracy metric is prescribed in the PDF.

## Resumed setup verification

**What, why and how.** Reused the existing Python environment and checked pinned imports with pip and Python. Compared the four original CSVs and the scorer against the existing SHA256 manifest and verified each backup byte for byte.

**Result.** Python 3.12.14 and all required imports passed. Pip reported no broken dependencies. All original hashes matched.

## Step 1 | Audit and exploratory charts

**What, why and how.** Ran src/audit.py on all original files. Read IDs as strings, checked date parsing, numeric conversions, hidden blanks, duplicate rows and IDs, normalized names, coordinate consistency and road to straight line distance. Used supplied coordinates for the map.

**Result.** Training has 48,000 rows from January through October 2025. Validation has 12,000 inputs in November and December, with no labels. All validation IDs match the template. The audit confirmed the stated weight and market missing counts, 675 prices outside the stated bounds, eight new cities across 1,447 rows, and one coordinate pair per city. No duplicate rows or IDs, same city trips, date parse failures or naming collisions were found. Road distance was never shorter than straight line distance. In training and validation respectively, 22 and 16 ratios exceeded two. The most extreme validation ratio was 78.50, so keep its row and check its prediction. Distance to price per mile Spearman correlation was -0.736.

**Quote signal.** Typical direct gaps were 0.063 to 0.073 dollars per mile in Jan, Feb, Mar, Jun and Sep. The reversed signal gap was 0.071 to 0.083 in Apr, May, Jul and Oct. August Pearson correlation was -0.014. Validation has no rate labels, so only proxy checks are possible. Correlations with mileage and weight were 0.014 and 0.016. No stable pricing relationship is evident. Do not use this feature in submission predictions.

**Differences and decisions.** Index values vary within each date. The median daily interquartile range was 0.033 in training and 0.033 in validation. Daily medians can still fill all missing index values. The comparable Dry Van lane slice at 330 to 390 miles was $757.93 to $934.37 across 21 rows. This defined comparison differs from the supplied approximate upper bound. The six charts, their findings and choices are in reports/audit.json.

## Step 2 | Time splits

**What, why and how.** Ran src/split.py. Used expanding history and two-month test windows to match the submission horizon. Selected the hidden cities by seed 42 from the upper half of city frequency in the second fold's fit period. Removed trips touching those cities during fitting and scored only trips touching them in the later window.

**Result.** Fold 1 fits 19,110 Jan to Apr loads and tests 9,696 May to Jun loads. Fold 2 fits 28,806 Jan to Jun loads and tests 9,671 Jul to Aug loads. Final holdout fits 38,477 Jan to Aug loads and tests 9,523 Sep to Oct loads. The city stress test fits 21,998 and evaluates 2,327 rows for Atlanta, Hartford, Memphis, Montgomery, Richmond and Syracuse. All splits have disjoint time ranges. The September and October model scores will remain unseen until selection is fixed.

## Step 3 | Cleaning

**What, why and how.** Ran src/clean.py. A common transformation takes absolute weights, adds a missing-weight flag, fills missing weight with the cleaned fit median and fills missing market index from the median for that date in the current input file. A fit-only median is the index fallback. Passed a separate training-only price filter at $1.20 to $4.00 per mile. No case folding was needed beyond trimming names. Kept all observed road miles even when the road to straight line ratio is unusual.

**Result.** The first and second folds removed 274 and 398 fit prices. Their test windows contain 124 and 133 prices outside the bounds. All test and validation rows stayed in order. The transform corrected 145 negative weights and filled 165 weights and 249 index values when checked on the 12,000 submission inputs. No missing weight or index remained. Test scores for both all rows and in-range rows follow in the baseline and model steps.

## Step 4 | Baselines

**What, why and how.** Ran src/baselines.py on the same two windows and evaluated predictions in dollars. The reference models were overall median rate per mile, equipment and road-mile-band medians with fallback, and a Ridge model with a smooth distance curve, equipment, weight and index. Compared the entire test window with an in-range slice to show the effect of suspect prices.

**Result.** Full-window MAEs in May to June were $241.78, $201.96 and $125.18 in baseline order. July to August MAEs were $249.01, $134.82 and $114.26. Ridge in-range MAEs were $71.62 and $62.31. Stored all scores in reports/baselines.json.

## Step 5 | Features

**What, why and how.** Ran src/feature_check.py across the two development windows. Measured contribution from market index, weekday, city identities and coordinate-derived geometry with Ridge. The allowlist blocks IDs, the target, the raw date and quote_signal. Calculated direction from supplied coordinates and used straight line miles as a geometry feature. Never used calendar month or assumed holiday effects. Did not use target averages because the city and geometry variants provide simpler comparisons.

**Result.** Mean in-range MAE was $105.83 without index for the core model and $66.76 with it. Adding geometry gave $59.17 and adding weekday gave $57.49. All groups gave $52.26. Omitting geometry from the full Ridge model gave $52.02, while omitting weekday gave $54.10. Omitting market index from the full model gave $96.70. Market index is the dominant time-level input. Keep the best Ridge set and compare it with a geometry-inclusive candidate and a linear level model plus LightGBM residuals.


## Step 6 | Model comparison

**What, why and how.** Ran src/compare.py with seed 42. Compared Ridge, LightGBM, XGBoost, CatBoost and a Ridge price-level estimate plus LightGBM on residuals. Tested direct dollars, squared loss and either Huber or absolute loss. Tuned two settings each for the strongest two families. Ranked on the mean in-range MAE across development windows while retaining every row in the full metrics.

**Result.** Selected the Ridge level plus Huber LightGBM on log dollars per mile. Its mean full MAE was $103.41 and mean in-range MAE was $50.48. The best tuned Ridge scored $104.78 and $51.87. More residual trees or different leaf sizes gave no improvement. The geometry-inclusive winner beat its no-geometry variant on the ordinary folds ($50.48 vs $50.70) and on hidden cities ($45.42 vs $50.10 in-range). On the isolated August test, adding raw quote_signal increased Ridge in-range MAE from $60.73 to $61.77. Using the raw signal as price per mile gave $271.29. The submission feature list excludes the signal and anything derived from it. The locked settings are in reports/selected_model.json.

## Step 7 | Error analysis and final holdout

**What, why and how.** Ran src/evaluate.py with the frozen design. Compared in-range training and forward errors, split errors by mileage, equipment, month, pickup longitude band and city coverage, and reviewed the largest 30 errors from development and from the final holdout. The worst-row files stay local. Scored September and October only after the design was fixed.

**Result.** In-range train to test MAE was $35.77 to $50.54 in fold 1 and $40.11 to $50.43 in fold 2, showing a generalization gap. On the final 9,523 rows the MAE was $165.12, RMSE $649.24, MAPE 7.08%, median percentage error 4.60% and R squared 0.8190. The 9,379 in-range rows had MAE $110.06 and mean error -$109.78. Every one of the 30 largest errors was outside the price bounds, but the common underpricing within the bounds also matters. In-range MAE was $32.26 up to 350 miles and $192.81 above 1,500 miles. September error was higher than October. All holdout cities were seen, so the earlier hidden-city experiment supplies that comparison. The size and sign of the bias indicate the relationship changed later in the year. Did not use holdout scores to change the model.

## Step 8 | Validation and December predictions

**What, why and how.** Ran src/train.py with the frozen model and refit on all eligible labeled rows. Joined validation predictions by the original string ID and kept template order. Matched December route coordinates from training and used the median input market index for each date from validation.csv. Validation labels were unavailable and the model was never fit on any validation row. Fitted the same design with market index removed for the December sensitivity check.

**Result.** Fit used 47,325 labeled rows after excluding 675 suspect prices. Wrote 12,000 finite, positive validation prices across exactly the required IDs. Prices ranged from $187.97 to $6,653.22 and no predicted rate per mile was outside the stated price bounds. December kept all its original input values and seven columns. Its range was $803.42 to $823.99 with market index and $818.75 to $837.13 without market index. All 31 final values fell within the observed comparable lane range. The alternate predictions and daily index are in reports/december_sensitivity.csv.

## Step 9 | Official scorer

**What, why and how.** Installed the supplied scorer requirements in the existing environment and ran the official scorer against both finished CSVs. Opened the generated December chart and compared the values in the chart with the CSV and comparable training loads.

**Result.** The unchanged scorer accepted 12,000 validation predictions and 31 December predictions. The chart has a repeating weekday pattern and a small upward movement consistent with the market input. Its largest day to day change was $7.99 on December 20. The profile was neither flat nor dominated by a sudden spike. All estimates were within the observed comparable lane range. No values were smoothed or edited. The scorer verifies file format and chart construction. It has no access to the final validation prices.

## Step 10 | Repository and reproduction

**What, why and how.** Added setup and reproduction instructions and verified them in a clean temporary folder containing only source, the frozen configuration and copies of the original assessment inputs. Ran src/train.py twice, compared SHA256 hashes across both runs and the delivery directory, then ran the scorer from the clean folder.

**Result.** Both runs produced identical validation and December CSVs, including the sensitivity and repository copies. The clean copy scorer passed. The scorer and three untouched source CSVs still matched their original hashes. The six December input fields and row order were unchanged. The repository keeps a copy of the completed December CSV in reports/. Original inputs and the brief are excluded from version control.

## Step 11 | Reviewer report

**What, why and how.** Built docs/Submission_Report.docx from the decisions and verified results. It covers the data corrections, quote diagnostic, chronological split, model comparison, full and in-range holdout findings, official December chart, limitations and commands.

**Result.** Reopened and rendered all four pages. Verified the tables, two embedded figures and core quoted scores against the JSON outputs. LibreOffice was not available on the host, so layout was checked with a local DOCX renderer. Its evaluation markings appear only in the temporary render. The delivered DOCX has no such markings.

## Price level revision

**What and why.** The original model underpredicted in September and October. After seeing this, tested a linear trend in the price level. Those two months are no longer an untouched holdout. The six overlapping two-month windows start in April through September. Each fit uses only dates before the window.

**How.** Version A adds days since January 1, 2025 to the Ridge stage only. Version B fits a linear level using daily median market index and days to explain daily median log price per mile residuals. LightGBM handles individual load effects using physical and route features. The stages alternate three times, followed by a final level fit. Neither trend version feeds an elapsed-day counter to LightGBM. Version B also excludes weekday and market index from its tree.

**Result.** Equally weighting the six full-window MAEs gave $126.82 for the original, $121.58 for A and $111.12 for B. Mean signed biases were -$71.43, +$1.76 and -$7.93. Both trend versions worsened July and August. The revised September and October MAE was $103.09 and bias was -$64.81. These are retrospective figures. Stored every window in reports/trend_comparison.csv and selected B by average MAE.

**Audit and outputs.** The quote plot shows $1.20 to $4.00 per mile. Absolute road-mile Spearman correlations were 0.76 to 0.79 in the informative months, with both signs. November and December were +0.018 and +0.011. The December audit uses the supplied file when its original backup is absent. Rebuilt both prediction files and ran the unchanged scorer. December estimates were $837.30 to $867.38, with a largest daily movement of $10.66. The model without market index gave $852.09 to $856.74. All main December predictions were inside the comparable historical range.

**Verification.** In a clean copy, the audit passed with both a blank and a filled December input and no backup. Two training and scorer runs produced identical prediction files and chart. The reviewer report was rebuilt with the revised comparison and reopened to check the layout and figures.
