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
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 500" width="1100" height="500" role="img" aria-labelledby="t d" xmlns:c2pa="http://c2pa.org/manifest">
  <title id="t">AlphaDefense decision flow (design target)</title>
  <desc id="d">A transaction passes through rules, a calibrated ML score and a cost-based decision layer. It is approved when fraud probability is below 3 percent, sent to review between 3 and 70 percent, and declined above 70 percent, using example costs. This is a design target, not built yet.</desc>
  <style>
    text { font-family: "Segoe UI", Helvetica, Arial, sans-serif; }
    .title { font-size: 24px; font-weight: 700; fill: #E8F3F1; }
    .sub { font-size: 14px; fill: #9DBDBA; }
    .name { font-size: 14px; font-weight: 700; text-anchor: middle; fill: #E8F3F1; }
    .desc { font-size: 12px; text-anchor: middle; fill: #9DBDBA; }
    .band { font-size: 12px; font-weight: 600; text-anchor: middle; }
    .key { font-size: 12px; fill: #9DBDBA; }
    .tag { font-size: 12px; fill: #F2B84B; }
    .ct { font-size: 15px; font-weight: 700; }
    .cl { font-size: 12px; fill: #CFE3E0; }
    .cf { font-size: 12px; fill: #9DBDBA; }
    .box { fill: none; stroke: #5E7F86; stroke-width: 1.5; stroke-dasharray: 5 5; }
    .core { fill: #14343C; stroke: #5E7F86; stroke-width: 1.5; stroke-dasharray: 5 5; }
    .ok { fill: none; stroke: #7FD1C3; stroke-width: 1.5; stroke-dasharray: 5 5; }
    .rv { fill: none; stroke: #F2B84B; stroke-width: 1.5; stroke-dasharray: 5 5; }
    .no { fill: none; stroke: #E9806E; stroke-width: 1.5; stroke-dasharray: 5 5; }
    .line { stroke: #3C6B6B; stroke-width: 2; fill: none; stroke-dasharray: 6 8; animation: flow 1.6s linear infinite; }
    .card { fill: #14343C; stroke-opacity: 0.35; stroke-width: 1.5; animation: hl 12s infinite; }
    .c2 { animation-delay: 4s; }
    .c3 { animation-delay: 8s; }
    @keyframes flow { to { stroke-dashoffset: -28; } }
    @keyframes hl {
      0%, 24% { stroke-opacity: 0.35; stroke-width: 1.5; }
      26%, 58% { stroke-opacity: 1; stroke-width: 3.5; }
      60%, 100% { stroke-opacity: 0.35; stroke-width: 1.5; }
    }
    @media (prefers-reduced-motion: reduce) { .line, .card { animation: none; } }
  </style>

  <rect width="1100" height="500" rx="14" fill="#0F2A33"/>

  <text x="40" y="48" class="title">How a decision gets made</text>
  <text x="40" y="74" class="sub">Each transaction is approved, reviewed or declined by comparing expected costs, not by one fixed score cutoff.</text>

  <!-- edges -->
  <path class="line" d="M160 190 L210 190"/>
  <path class="line" d="M330 190 L380 190"/>
  <path class="line" d="M500 190 L550 190"/>
  <path class="line" d="M670 190 C730 190 730 110 790 110"/>
  <path class="line" d="M670 190 L790 190"/>
  <path class="line" d="M670 190 C730 190 730 270 790 270"/>
  <path class="line" d="M920 190 L960 190"/>

  <!-- main nodes -->
  <rect class="box" x="40" y="160" width="120" height="60" rx="10"/>
  <text x="100" y="196" class="name">Transaction</text>

  <rect class="box" x="210" y="160" width="120" height="60" rx="10"/>
  <text x="270" y="196" class="name">Rules</text>
  <text x="270" y="244" class="desc">5-8 patterns</text>
  <text x="270" y="260" class="desc">mined from EDA</text>

  <rect class="box" x="380" y="160" width="120" height="60" rx="10"/>
  <text x="440" y="196" class="name">ML score</text>
  <text x="440" y="244" class="desc">calibrated fraud</text>
  <text x="440" y="260" class="desc">probability, p</text>

  <rect class="core" x="550" y="160" width="120" height="60" rx="10"/>
  <text x="610" y="196" class="name">Decision layer</text>
  <text x="610" y="244" class="desc">picks the action with</text>
  <text x="610" y="260" class="desc">the lowest expected cost</text>

  <!-- outputs with the parameter band written on each -->
  <rect class="ok" x="790" y="82" width="130" height="56" rx="10"/>
  <text x="855" y="106" class="name">Approve</text>
  <text x="855" y="126" class="band" fill="#7FD1C3">p below 3%</text>

  <rect class="rv" x="790" y="162" width="130" height="56" rx="10"/>
  <text x="855" y="186" class="name">Review queue</text>
  <text x="855" y="206" class="band" fill="#F2B84B">p from 3% to 70%</text>

  <rect class="no" x="790" y="242" width="130" height="56" rx="10"/>
  <text x="855" y="266" class="name">Decline</text>
  <text x="855" y="286" class="band" fill="#E9806E">p above 70%</text>

  <rect class="box" x="960" y="162" width="110" height="56" rx="10"/>
  <text x="1015" y="186" class="name">FinGuard AI</text>
  <text x="1015" y="204" class="desc">drafts the SAR</text>

  <!-- travelling transactions: each moves for 3s then fades; cycle is 12s -->
  <circle r="7" fill="#7FD1C3" opacity="0">
    <animateMotion dur="12s" begin="0s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.25;1" path="M100 190 L610 190 C730 190 730 110 790 110"/>
    <animate attributeName="opacity" dur="12s" begin="0s" repeatCount="indefinite" values="0;1;1;0;0" keyTimes="0;0.01;0.26;0.3;1"/>
  </circle>
  <circle r="7" fill="#F2B84B" opacity="0">
    <animateMotion dur="12s" begin="4s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.25;1" path="M100 190 L790 190"/>
    <animate attributeName="opacity" dur="12s" begin="4s" repeatCount="indefinite" values="0;1;1;0;0" keyTimes="0;0.01;0.26;0.3;1"/>
  </circle>
  <circle r="7" fill="#E9806E" opacity="0">
    <animateMotion dur="12s" begin="8s" repeatCount="indefinite" calcMode="linear" keyPoints="0;1;1" keyTimes="0;0.25;1" path="M100 190 L610 190 C730 190 730 270 790 270"/>
    <animate attributeName="opacity" dur="12s" begin="8s" repeatCount="indefinite" values="0;1;1;0;0" keyTimes="0;0.01;0.26;0.3;1"/>
  </circle>

  <!-- parameter key -->
  <text x="40" y="332" class="key">p = model's fraud probability.  L = loss if a fraud is approved.  F = cost of wrongly declining a good customer.  R = cost of one manual review.</text>
  <text x="40" y="350" class="tag">Example costs: L = Rs 5,000, F = Rs 500, R = Rs 150. Real values replace these later. Review beats approve above p = R / L, and beats decline below p = 1 - R / F.</text>

  <!-- legend cards, each lights up when its dot arrives -->
  <rect class="card" x="40" y="372" width="320" height="112" rx="10" stroke="#7FD1C3"/>
  <text x="58" y="398" class="ct" fill="#7FD1C3">Approve</text>
  <text x="58" y="418" class="cl">Chosen when fraud looks unlikely (below 3%)</text>
  <text x="58" y="436" class="cf">Cost = p x L, the loss if we are wrong</text>
  <text x="58" y="456" class="cf">Example: p = 1%, expected loss Rs 50,</text>
  <text x="58" y="472" class="cf">cheaper than a Rs 150 review.</text>

  <rect class="card c2" x="390" y="372" width="320" height="112" rx="10" stroke="#F2B84B"/>
  <text x="408" y="398" class="ct" fill="#F2B84B">Review</text>
  <text x="408" y="418" class="cl">Chosen when the model is unsure (3% to 70%)</text>
  <text x="408" y="436" class="cf">Cost = R, a fixed fee for one manual review</text>
  <text x="408" y="456" class="cf">Example: p = 30%. Approve risks Rs 1,500,</text>
  <text x="408" y="472" class="cf">decline risks Rs 350, review costs Rs 150.</text>

  <rect class="card c3" x="740" y="372" width="320" height="112" rx="10" stroke="#E9806E"/>
  <text x="758" y="398" class="ct" fill="#E9806E">Decline</text>
  <text x="758" y="418" class="cl">Chosen when fraud is very likely (above 70%)</text>
  <text x="758" y="436" class="cf">Cost = (1 - p) x F, blocking a good customer</text>
  <text x="758" y="456" class="cf">Example: p = 90%. Decline costs Rs 50,</text>
  <text x="758" y="472" class="cf">approve risks Rs 4,500, review Rs 150.</text>
<metadata><c2pa:manifest>AAAWgmp1bWIAAAAeanVtZGMycGEAEQAQgAAAqgA4m3EDYzJwYQAAABZcanVtYgAAAEdqdW1kYzJtYQARABCAAACqADibcQN1cm46YzJwYTo2NGMyMzM2Ni0zMmY2LTQzNmUtOWFlNy0zNDI3ZDczOTIzMjMAAAADl2p1bWIAAAApanVtZGMyYXMAEQAQgAAAqgA4m3EDYzJwYS5hc3NlcnRpb25zAAAAALxqdW1iAAAARGp1bWRjYm9yABEAEIAAAKoAOJtxE2MycGEuaW5ncmVkaWVudC52MwAAAAAYYzJzaPclMxvTaCtRdESA5Nx9yv4AAABwY2JvcqNpZGM6Zm9ybWF0bWltYWdlL3N2Zyt4bWxqaW5zdGFuY2VJRHgseG1wOmlpZDplYzk4ZGFiYi1lN2Y2LTRjODktYmQ0Yy04MTc0ODM1OTYzNjVscmVsYXRpb25zaGlwaHBhcmVudE9mAAAB4mp1bWIAAABBanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5hY3Rpb25zLnYyAAAAABhjMnNoR6alsy7arwphsR4hu/BB6wAAAZljYm9yomdhY3Rpb25zgqJmYWN0aW9ua2MycGEub3BlbmVkanBhcmFtZXRlcnOha2luZ3JlZGllbnRzgaJjdXJseC1zZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmluZ3JlZGllbnQudjNkaGFzaFggKuliXC/VCojTrkisSH1cLxDAREgaf+Dx3irSSTx3OSGkZmFjdGlvbngdY29tLmFudGhyb3BpYy5jbGF1ZGUucHJvdmlkZWRqcGFyYW1ldGVyc6F4H2NvbS5hbnRocm9waWMub3JpZ2luLWNvbmZpZGVuY2VndW5rbm93bmtkZXNjcmlwdGlvbnhmQ2xhdWRlIHByb3ZpZGVkIHRoaXMgZmlsZSBhdCB0aGUgcmVxdWVzdCBvZiBhIHVzZXIgYW5kIG1heSBoYXZlIGNyZWF0ZWQgb3IgbW9kaWZpZWQgdGhlIGZpbGUgY29udGVudHMubXNvZnR3YXJlQWdlbnShZG5hbWVmQ2xhdWRlcmFsbEFjdGlvbnNJbmNsdWRlZPUAAADIanVtYgAAAEBqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmhhc2guZGF0YQAAAAAYYzJzaG1dXBrVmaB3etlvUnaQu/0AAACAY2JvcqVjYWxnZnNoYTI1NmNwYWRMAAAAAAAAAAAAAAAAZGhhc2hYIFYlgTrRdi0oDEtPqw3lD5uTYIS5OdLGogGUgQO88WGQZG5hbWVuanVtYmYgbWFuaWZlc3RqZXhjbHVzaW9uc4GiZXN0YXJ0GR4YZmxlbmd0aBkeBAAAAj5qdW1iAAAAJ2p1bWRjMmNsABEAEIAAAKoAOJtxA2MycGEuY2xhaW0udjIAAAACD2Nib3KlY2FsZ2ZzaGEyNTZpc2lnbmF0dXJleE1zZWxmI2p1bWJmPS9jMnBhL3VybjpjMnBhOjY0YzIzMzY2LTMyZjYtNDM2ZS05YWU3LTM0MjdkNzM5MjMyMy9jMnBhLnNpZ25hdHVyZWppbnN0YW5jZUlEeCx4bXA6aWlkOjhiMmY2ZmUxLTAxMDctNGJjZS1iZTUyLWY5ZmQ0NWM4M2ZiMHJjcmVhdGVkX2Fzc2VydGlvbnODomN1cmx4LXNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCAq6WJcL9UKiNOuSKxIfVwvEMBESBp/4PHeKtJJPHc5IaJjdXJseCpzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmFjdGlvbnMudjJkaGFzaFggO/OKS9aosUqTRr6gVkpMeKBdJ6ldfwGG1BZGIaCphlKiY3VybHgpc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5oYXNoLmRhdGFkaGFzaFggcXHDEROlOEtryfAo8BbrMdazUWYFM+dSIpwo4ZwoVpx0Y2xhaW1fZ2VuZXJhdG9yX2luZm+jZG5hbWVvQW50aHJvcGljIEZpbGVzZ3ZlcnNpb25lMS4wLjBrc3BlY1ZlcnNpb25lMi40LjAAABA4anVtYgAAAChqdW1kYzJjcwARABCAAACqADibcQNjMnBhLnNpZ25hdHVyZQAAABAIY2JvctKEWQISogEmGCFZAgowggIGMIIBjaADAgECAhRA5aAK7sI50L64g/oGQgU9Z1UTADAKBggqhkjOPQQDAzBJMRcwFQYDVQQKEw5BbnRocm9waWMsIFBCQzEuMCwGA1UEAxMlQW50aHJvcGljIENvbnRlbnQgQ3JlZGVudGlhbHMgUm9vdCBDQTAeFw0yNjA4MDcxODQzNTZaFw0yODA4MDYxOTQzNTZaMEQxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMSkwJwYDVQQDEyBBbnRocm9waWMgQ2xhdWRlIENvbnRlbnQgU2lnbmluZzBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABJh6CmvLUBgFFNU0vUKlOVtE6djd17L5SuwX0LemFisBM3dkd/3cyjxFA3Qo5S46fX0/ihY0VZ7mfb9KF703t5OjWDBWMA4GA1UdDwEB/wQEAwIHgDAVBgNVHSUEDjAMBgorBgEEAYPoXgIBMAwGA1UdEwEB/wQCMAAwHwYDVR0jBBgwFoAUzlHiBIFOZFsj+OPEz5o+nMHXXMIwCgYIKoZIzj0EAwMDZwAwZAIwMXMdFJ4BetLLVY7ORuE9noqbbAZOZn/aArXyTwFAZfKrPzxF2vPoJNf1+UCdg1XGAjBwX1zd9WGqYkqmL5SFqw1QySjr1zJfpJM9+1rdDwSPLMOPOjKuiXjoU/pUUeG9RwmhY3BhZFkNngAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPZYQPT8czsTdr+IO+LJLIlysTjLUvvNwq6upJ+WFf6RAJKdMN4uVmbuU89OcmJ8+LgCKBd4aov9szpABajVXpMnxUg=</c2pa:manifest></metadata></svg>
