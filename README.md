
# Spotter Freight Rate Prediction

This solution estimates the posted price of a truckload in dollars. Ridge estimates the overall log price per mile. LightGBM learns the remaining error. Both are trained on Spotter's labeled January through October loads for the final predictions.

## Set up

Use Python 3.12. Create or reuse a virtual environment. Install the supplied scorer requirements and the pinned model dependencies together.

**PowerShell**

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-train.txt

**macOS or Linux**

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt -r requirements-train.txt

Use the virtual environment's Python for the commands below. The example commands assume it is active. Put your original Spotter files in data/ with these names.

| Input | Use |
| --- | --- |
| train_test.csv | Fit all model weights and learned preprocessing |
| validation.csv | Score the supplied input rows and take December daily index medians |
| validation_predictions_template.csv | Supply the exact output ID order |
| december_chart_inputs.csv | Supply the fixed lane and daily dates |

## Recreate the outputs

From the project root, run:

    python src/train.py
    python src/check.py

The first command refits the frozen model specified in reports/selected_model.json. It creates validation_predictions.csv, updates only predicted_rate in the December input, and saves a December copy and a market-index sensitivity CSV in reports/. Rerunning it is safe. The second command calls the original scorer and creates scorer_results/candidate_december.png.

## Reproduce development checks

Run these in order with the original files. To recreate the audit after a scoring run, restore the original December input before taking its backup.

    python src/audit.py
    python src/split.py
    python src/clean.py
    python src/baselines.py
    python src/feature_check.py
    python src/compare.py

The audit uses the backed up original December template if present. Without a backup, place a copy of the original template in backups/original/. The final holdout results are recorded in reports/holdout.json. The evaluator refuses to rerun them in the same checkout to protect the one-time check. To reproduce the holdout in a fresh review copy, omit the existing holdout result and run python src/evaluate.py after model selection. Never change the model based on that result and reuse the same months as an independent test.

## What to review

- docs/Submission_Report.docx explains the solution and the holdout results.
- docs/decisions.md records the decisions and how they were checked.
- reports/model_comparison.json retains the fold metrics, the hidden-city test and the isolated quote-signal diagnostic.
- reports/december_predictions.csv contains the completed December file. reports/december_sensitivity.csv shows the predictions with and without the index.
- scorer_results/candidate_december.png is the official chart.

The assessment inputs, the original brief and the virtual environment are excluded from Git. No external data was used. The model sees neither quote_signal nor validation outcomes. Validation accuracy is available only to Spotter.
