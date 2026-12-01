# Contributions

*It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Antonio | antoniovicenzo | Human labels of the 28 offers, evaluation run, Render deployment, live testing and ratings, drift threshold and prices, app interface, report |
| Edgar | EBranValle | Repository owner, project set-up and first version of the code, Gemini integration, evaluation runs |
| Juan Carlos | juchavarriav | Contributed with the report and presentation|
| Emanuel | emanuelhenriquez | Contributed with the report and presentation  |
| Sebastián | sdelgadoapar | Pair programming with Edgar on the first version of the code: pipeline, churn model, Gemini agent, evaluation and monitoring |
| Gonzalo | GonzaloRuiz52 | Contributed with report and presentation |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-28 | Edgar & Sebas | Set up the repo from the template; first version of the pipeline, churn model, Gemini agent, evaluation sets, judge and monitoring |
| 2026-11-28 | Edgar & Sebas | Gemini key handling in `.env.example`; fixes to the agent (final answer on the last step); evaluation runs with Gemini |
| 2026-11-28 | Antonio | Labelled all 28 offers against the judge's rubric (`eval/human_labels.csv`); agreement with the judge 28/28 |
| 2026-11-28 | Antonio | Drift threshold from a measured false-alarm rate, and current Gemini prices; merged PR #4 |
| 2026-11-28 | Antonio | Re-ran the evaluation with the labels and new prices |
| 2026-11-28 | Antonio | Deployed the app on Render (https://churn-rescue.onrender.com) |
| 2026-11-28 | Antonio | Restyled the app interface; merged PR #5 |
| 2026-11-28 | Antonio | Sent 25 test customers to the live app and rated the offers |
| 2026-11-28 | Antonio | Drafted REPORT.md and CONTRIBUTIONS.md |
| 2026-11-30 | JuanCa | Did the report, and put it in CONTRIBUTIONS.md |
| 2026-11-30 | Emanuel | Helped with the presentation and revise the report, and put it in CONTRIBUTIONS.md |
