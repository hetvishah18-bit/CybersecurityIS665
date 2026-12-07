# Model Card: Memory-Dump Malware Detector (RAM Defenders, Group 3, IS 665)

## Model details
- **Model:** XGBoost classifier (300 rounds, depth 6, learning rate 0.1, 80% row/column sampling), binary output = probability that a memory dump comes from an infected machine. Alert cut-off 0.5.
- **Second-opinion model (optional):** adversarially trained XGBoost on 35 process-level columns, combined with the main model by an OR rule (`step13_final_checks.py`).
- **Type model:** 3-class XGBoost (ransomware / spyware / trojan), reported as a ranked suggestion only.
- **Baseline:** logistic regression (log(1+x), standard scaling, C = 0.1).
- **Code:** this repository; seed 42 everywhere (`helpers.SEED`). Version: final report, December 2026.

## Intended use
Analyst-support tool in a security operations center (SOC): scores memory-forensics features from Windows endpoints and opens a ticket for a human analyst. It helps decide *which hosts to examine first*.

## Out-of-scope uses
- Automatic quarantine, blocking, or deletion without a human check.
- Windows versions, machine images or feature extractors it was not tested on (see Limitations) without a local false-alarm test first.
- Claims about "fileless" malware specifically: the data has no fileless label.
- Judging people (employees, users); the model scores machines, not behavior of individuals.

## Training data
CIC-MalMem-2022 (Canadian Institute for Cybersecurity), Kaggle copy. 58,596 Windows 10 memory dumps from lab virtual machines, 55 Volatility-derived numeric columns, 50% safe / 50% malware, 15 malware families in 3 types. After cleaning: 57,661 rows, 46 columns (39 original + 7 ratios). Training = Split B train + validation (12 families).

## Evaluation data
- Split B validation: 3 unseen families (Shade, CWS, Emotet), 10,260 dumps.
- Leave-one-family-out over 12 families, 48,345 dumps.
- Locked test (opened once): Conti, TIBS, Reconyc + held-out safe dumps, 9,316 dumps.
- External: 9 public infected Windows XP memory images (Cridex, BlackEnergy 2, CoreFlood, Laqma, Prolaco, Sality, SilentBanker, Tigger, Zeus), features rebuilt with Volatility 2.6.1.

## Metrics (cut-off 0.5)
| Evaluation | Recall | False alarm rate | PR-AUC |
|---|---|---|---|
| Locked test families | 0.9982 [0.9941-1.0000] | 0.00% (0 of 4,385) | 1.0000 |
| Leave-one-family-out | 0.9974 [0.9952-0.9991] | 0.01% (3 of 24,846) | 0.9996 |
| External XP images | 9 of 9 flagged [0.66-1.00] | not measurable (no clean images) | - |

Type naming: 69.7% on new samples of known families, 51.1% on new families, 62.2% on the locked test (goal was 80%; guessing ~35%).

## Limitations
- Much of the signal is machine state (service counts, DLL/handle counts) that differs between the safe and infected lab machines; only 5-17% of malware dumps show injected-code signs outside the safe range.
- The external XP test has no clean images; the 9/9 result is driven mostly by Windows XP vs Windows 10 differences.
- Errors are concentrated: 60 of 62 leave-one-family-out misses are Spyware-Transponder dumps that look like the safe machine.
- An attacker who copies all 35 process-level columns from a clean machine evades the process-only model.

## Ethical and privacy considerations
Raw memory can contain passwords, keys and personal data. The model only needs counts and averages; keep raw dumps only for confirmed incidents under incident-response access controls. No malware was executed in this project; external images were only read.

## Monitoring needs
Weekly drift check (PSI > 0.2 on the 6 most stable SHAP columns, or unseen service counts); analyst-confirmed false alarm rate > 0.5% over 7 days; every confirmed miss reviewed within 24 h; retrain with a held-out-family recall check before release.

## AI-use disclosure
Claude (Anthropic) helped write the Deliverable 3-4 analysis code (eval_tools.py, step5-step14, tests), process the external images, and draft report text and figures. The team ran `python run_all.py`, checked the reported numbers against `results/*.json`, and is responsible for the results.
