
# Spotter Freight Rate Prediction

This solution estimates the posted price of a truckload in dollars. A linear daily level uses the median market index and elapsed days to estimate the log price per mile. LightGBM learns the remaining load effects using physical and route inputs. Both stages are fit on Spotter's labeled January through October loads for final predictions.

## Why the model changed

The first version underpredicted in September and October. After seeing that result, we tested two time trends on six expanding windows from April through October. We compared the original model, Ridge with a linear day term, and an alternating daily level. The daily level had the lowest mean full-window MAE. Both trend versions made July and August worse. September and October took part in this revised comparison and are no longer an untouched holdout. The results and signed bias for every window are in reports/trend_comparison.csv.

## Set up

Use Python 3.12. Create or reuse a virtual environment. Install the supplied scorer requirements and the pinned model dependencies together.

**PowerShell**

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-train.txt

**macOS or Linux**

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt -r requirements-train.txt

Use the virtual environment's Python for the commands below. The example commands assume it is active. Put your original Spotter files in data/ with these names.

- train_test.csv supplies labels and inputs for learning.
- validation.csv supplies the future input rows and December daily index medians.
- validation_predictions_template.csv supplies the exact output ID order.
- december_chart_inputs.csv supplies the fixed lane and daily dates.

## Recreate the outputs

From the project root, run:

    python src/train.py
    python src/check.py

The first command refits the selected model specified in reports/selected_model.json. It creates validation_predictions.csv, updates only predicted_rate in the December input, and saves a December copy and a market-index sensitivity CSV in reports/. Rerunning it is safe. The second command calls the original scorer and creates scorer_results/candidate_december.png.

## Reproduce development checks

Run these in order with the supplied files.

    python src/audit.py
    python src/split.py
    python src/clean.py
    python src/baselines.py
    python src/feature_check.py
    python src/compare.py
    python src/trend_review.py

The audit prefers the backed-up December template when available and reads data/december_chart_inputs.csv when no backup exists. The original development comparison writes reports/original_selected_model.json. The trend review selects the revised model and writes reports/selected_model.json. The first model's historic holdout is in reports/holdout.json. The revised September and October metrics are in reports/revised_september_october.json and are retrospective.

## What to review

- docs/Submission_Report.docx explains the solution and the holdout results.
- docs/decisions.md records the decisions and how they were checked.
- reports/model_comparison.json retains the original fold metrics, hidden-city test and isolated quote-signal diagnostic.
- reports/trend_comparison.csv and reports/trend_comparison.json show the revised six-window comparison.
- reports/december_predictions.csv contains the completed December file. reports/december_sensitivity.csv shows the predictions with and without the index.
- scorer_results/candidate_december.png is the official chart.

The assessment inputs, the original brief and the virtual environment are excluded from Git. No external data was used. The model excludes quote_signal and all validation labels. It uses input market index medians by date for the November and December forecasts. Validation accuracy is available only to Spotter.
