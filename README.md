# Loadline

A private term-load check for students. You enter the numbers you already have — units enrolled,
units passed, average grade — and Loadline tells you how students with numbers like yours ended up,
which parts of your term are carrying the risk, and what would move the estimate.

Everything runs in the browser. No account, no server, no upload, no tracking.

**Live app:** https://mjanthony819.github.io/loadline/

Built for **Ryze Hacks 2026** (track: Student Wellbeing and Productivity), 10–17 December 2026.

---

## The problem

Students get their first real signal about how a semester is going at the *end* of it, when the
grades arrive and there is nothing left to change. The information that predicts trouble is already
sitting in a student portal in week six: how many units you enrolled in, how many assessments you
turned up for, how many you passed, what your average looks like. Almost nobody reads it as a
trajectory.

Institutional early-warning systems exist, but they are built for administrators, they score
students *about* them without showing them, and they are rarely honest about how uncertain they are.
Loadline turns the same modelling into something a student runs on themselves, in their own browser,
and shows its working.

## What it actually does

Two models, both logistic regression:

| | Features | Test AUC | Test Brier |
|---|---|---|---|
| Before results | 16 (enrolment information only) | 0.815 | 0.155 |
| After semester 1 | 21 (+ 5 semester-1 numbers) | 0.896 | 0.104 |

A majority-class guess scores Brier 0.218. Boosted trees were trained too and land within 0.002 AUC,
so the shipped model is the linear one, because its per-feature contributions are exact rather than
approximated — every bar in the result screen is a coefficient times a scaled input.

The result screen reports a **band**, the observed outcome rate for that band in the held-out test
set, the five largest contributions, and a live what-if on units passed and average grade.

## Evaluation, honestly

- One stratified 80/20 split (seed 20261210). The test set was scored once.
- Model selection ran on 5-fold cross-validation *inside* the training split only.
- Metrics: AUC, PR-AUC, Brier score, a reliability table, and a confusion matrix at 0.5. No "accuracy"
  headline on a 32%-positive target.
- Calibration is good at the extremes and drifts in the middle: predictions in the 0.35–0.60 range are
  the least trustworthy. That is stated in the app, not hidden.

## Data

`Predict students' dropout and academic success` — Realinho, Vieira Martins, Machado, Baptista &
Realinho (2021), UCI Machine Learning Repository, dataset 697.
4,424 students, 36 features, one Portuguese higher-education institution, cohorts up to 2019.
Licensed **CC BY 4.0**.

**The raw data is not in this repository.** Download it from
<https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success> into `data/`
if you want to retrain. Only the fitted coefficients ship (`app/model.json`).

## Known limits

- One institution, one country, cohorts up to 2019. Its base rate is 32% dropout, far above most
  Indian engineering colleges. Absolute probabilities will not transfer; the ranking of risk might.
- Features are administrative. Study hours, sleep, money stress, health and motivation are missing,
  and they matter more than anything in the model.
- Grades are on the Portuguese 0–20 scale.
- No fairness audit beyond a spot check by scholarship status and gender.
- Three low-weight inputs (application mode, application order, course) are fixed at the dataset median
  in the UI, because a student cannot reasonably answer them. Together they can move the estimate by
  up to about 7 points, which is real but smaller than any of the top drivers.
- This is a rate for a group of similar students. It is not a prediction about any individual, and
  it is not advice.

## Run it

```bash
cd app && python3 -m http.server 8000   # then open http://localhost:8000
```

Retrain (needs the UCI CSV in `data/data.csv`):

```bash
pip install pandas scikit-learn numpy
python3 src/train.py        # writes src/metrics.json
python3 src/export.py       # writes app/model.json
```

## AI disclosure

Built with an AI assistant (Instinct) for the code, the model pipeline and the copy. The dataset,
the modelling choices, the evaluation protocol and the stated limits are the submitter's, and the
submitter can explain and defend every part of it.

## Licence

Code: MIT. Dataset: CC BY 4.0, not redistributed.
