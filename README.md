AlphaDefense pipeline: data, EDA, models, explainability, risk and fairness, decision and serving, MLOps

AlphaDefense

A fraud detection system built the way a risk team would build it: time-aware validation, leakage checks, explainable decisions, and an honest account of what is finished and what is not.

Dataset: IEEE-CIS Fraud Detection (590,540 card transactions, about 3.5% fraud). The data is not in this repo.

Start here: Phase 1 EDA report (live) · Current results · Design decisions

Where the project stands
Stage	What it delivers	Status
Data and EDA	8 sub-phases: integrity, imbalance, missingness structure, distributions, categoricals, leakage audit, temporal structure, findings report	✅ Done, report is public
Models	XGBoost and LightGBM on 188 engineered features, time-aware validation	🔧 Building now (Phase 2)
Graph features	GraphSAGE neighbor features over shared cards, emails and devices, built without label leakage	⬜ Planned
Explainability	SHAP, LIME, DiCE, plus a failure log of 100 hand-read false positives and negatives	⬜ Planned
Risk and fairness	Aggregate fraud-rate monitoring (GARCH) and slice audits by amount, product and device	⬜ Planned
Decision layer and serving	Rules, cost-based decisions, FastAPI, Streamlit investigator dashboard, load test	⬜ Planned
MLOps	MLflow, Docker, GitHub Actions, Evidently, AWS SageMaker, shadow-mode test, go/no-go gate	⬜ Planned
Interpretability research	SHAP-variance idea (see below)	⬜ Planned

Deployment target: March 2027. This table is updated by hand when a phase closes.

Current results (Phase 2, in progress)

These are working numbers from time-ordered splits, not final ones. The final model will be reported once, on a holdout that was never used for tuning.

Check	Result
Did the EDA work help? (4 expanding time folds, same XGBoost settings)	Cleaned 188-feature table beat the raw table in 4 of 4 folds: mean PR-AUC 0.5788 vs 0.5028 (+0.0761)
Is the model learning real signal? (labels shuffled on purpose)	PR-AUC fell to 0.0327, about the fraud base rate of 0.0344. No hidden leak in the pipeline.
XGBoost on the last 20% of time (472,432 train / 118,108 test)	PR-AUC 0.5924, ROC-AUC 0.9223
What the top of the ranking looks like	Flagging the top 1% of transactions: 89.2% are fraud, catching 25.9% of all fraud
Overfitting, shown openly	Train PR-AUC 0.8998 vs test 0.5924. The gap is a known issue and is being worked on.
Result stability	Seeds 0, 1, 2 and 42 give the same score

Accuracy is deliberately not reported. With about 3.5% fraud, a model that approves everything scores about 96.5%.

System design
approve
decline
review
IEEE-CIS 590,540 transactions
EDA and feature cleaning 433 raw columns to 188 features
Time-aware split train on the past, test on the future
XGBoost, LightGBM
Graph features GraphSAGE
Calibrated fraud probability
Rules and cost-based decision layer
Approve
Decline
Investigator queue
SHAP, LIME, DiCE
FinGuard AI drafts the SAR

Solid green is done, amber is in progress, dashed is planned.

The decision layer is the part I care most about. A fixed score cutoff ignores cost. A missed fraud and a blocked good customer cost different amounts, and a manual review costs something too. The layer compares those three costs per transaction and picks the cheapest.

Decision flow: transaction, rules, ML score, decision layer, then approve (p below 3%), review (3% to 70%) or decline (above 70%), with example costs

Try it yourself: Decision explorer. Move the sliders for fraud probability and costs, and watch the decision change. (Example costs, a design explainer, not connected to a trained model.)

Engineering rules I hold this project to
Time order always. Train on earlier transactions, test on later ones. Shuffled splits leak the future and inflate scores.
Every encoding that uses the label is time-respecting. Target-encoded columns use only history that existed before each transaction, with smoothing so a card seen twice cannot look certain.
Prove a result before believing it. Shuffled-label test, repeated seeds, and fold-by-fold comparison, not one lucky split.
Metrics that fit the problem. PR-AUC and precision at top 1%. No accuracy.
No SMOTE. Class weighting only (reasons below).
A final number is reported once, on data the tuning never touched.
Design decisions and what I rejected
Decision	Why
No SMOTE	Synthetic rows would leak across the time split and break the mixed categorical and V-feature structure. Class weights only.
Class weight tuned on a validation slice inside training	The fraud-to-normal ratio (about 27.5) was too aggressive. A weight of 1.5 scored best on validation, so it is a measured choice.
No CatBoost	Its main advantage is native categorical handling, which the EDA had already solved upstream.
LightGBM used for a stated reason	It is histogram-based and lighter on memory, which matters on an 8 GB machine.
VaR and GARCH are not per-transaction detectors	IEEE-CIS has no persistent per-user time series. GARCH is kept only as an aggregate fraud-rate monitor.
Fairlearn and AIF360 are out of V1	The dataset has no sensitive-attribute column. The honest version is slice audits by amount, product and device.
Ensembling only if it clearly wins	A stack must beat the single best model by about 0.01 to 0.02 PR-AUC, not by noise.
ProductCD treated as a confounder	Several identity-field missingness patterns looked predictive but trace back to product type.
Research thread: SHAP variance as a fraud signal

Idea, not a claimed result. If a transaction's SHAP explanation is unstable compared with its nearest neighbors, that instability might flag transactions crafted to fool the model. The plan is to test it as a separate feature and report the outcome whether it helps or not.

What comes next
Project	Window	What it is
FinGuard AI	April to June 2027	Takes AlphaDefense's review-queue flags and drafts Suspicious Activity Reports with a tool-using agent and a verifier that checks every claim against evidence. Planned.
Inference Lab	June to July 2027	C++ inference benchmarking of a trained model through ONNX Runtime and TensorRT, with FP16 and INT8 and P50/P99 latency. Planned.
Author

Krrish Malhan, B.Tech CSE (AI and ML), targeting ML engineering roles in fraud and risk. LinkedIn · krrish.malhan.05@gmail.com  

![Alt text](.phase0_python_foundations/Alphadefense_working.svg)
