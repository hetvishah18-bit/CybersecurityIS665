# IS 665 Group 3 - Detecting Obfuscated Malware in Memory Dumps

## How to run
1. Install Python packages:  `pip install -r requirements.txt`
2. Download the CIC-MalMem-2022 CSV from Kaggle and put it in `data/` (name: `Obfuscated-MalMem2022.csv`).
3. Run everything:  `python run_all.py`   (or run the steps one by one)

## The steps (each file is short and has comments)
| File | What it does |
|---|---|
| `helpers.py` | Small shared functions (load data, read the Category text, make 7 ratio columns) |
| `step1_check_data.py` | Data-quality checks: missing values, duplicates, constant columns, outliers, labels, related dumps |
| `step2_explore_data.py` | Two charts (class balance, best columns) |
| `step3_prepare_and_split.py` | Cleaning, new columns, Split A (random) and Split B (hide whole malware families) |
| `step4_logistic_regression.py` | Trains logistic regression; recall, precision, false alarms, PR-AUC, 95% ranges, calibration, per-family recall |
| `eval_tools.py` | Shared model builders (LogReg / Random Forest / XGBoost), scoring, grouped bootstrap, leave-one-family-out |
| `step5_compare_models.py` | Deliverable 3: tunes and compares the 3 models (Split A, Split B, leave-one-family-out), cut-off tuning, malware-type naming under 3 designs |
| `step6_error_analysis.py` | Missed malware and false alarms; how many dumps show injected-code signs; lab side-effect check |
| `step7_generalization.py` | Opens the locked Split B test ONCE; hides a whole malware type; process-level columns only |
| `step8_adversarial.py` | Mimicry evasion attack on process-level columns + adversarial-training defense |
| `step9_shap_stability.py` | TreeSHAP on 5 re-trained XGBoost models; rank stability |
| `step10_error_figure.py` | Error-analysis figure |
| `step11_external_extract.py` | EXTERNAL test: rebuilds the 55 CIC columns from outside memory images with Volatility 2.6.1 (Python 2.7) |
| `step12_external_test.py` | Scores the outside images with the frozen models (recall + exact 95% range, out-of-range check) |
| `step12b_external_explain.py` | SHAP on the outside images: which columns pushed them toward "malware" |
| `step13_final_checks.py` | Final report: locked-test confusion matrices, speed/size of each model, OR-ensemble defense |
| `step14_workflow_figure.py` | Monitoring and response workflow diagram |
| `step15_eda_figure.py` | EDA figure: dumps per malware sample, injected-code signs by type |
| `tests/test_pipeline.py` | Validation checks (no leakage between splits, clean features, scoring helpers, headline results) |
| `MODEL_CARD.md` | Model card + AI-use disclosure |

## Live demo (in-class presentation)
After `python run_all.py`:
```
python demo.py --prepare      # once, about 30 seconds: trains and saves the demo models
python demo.py                # menu: 1 caught ransomware, 2 safe, 3 false alarm, 4 missed, 5 mimicry attack, 6 external XP image
python demo.py --all --auto   # rehearsal: every scenario, no prompts
```
Every alert asks the analyst to confirm, and the verdict is written to `results/demo_alert_log.csv` (feedback loop).
Backup screenshots of every scenario: `results/demo_backup/case1.png` ... `case6.png` (re-make with `python demo_screenshots.py`).

### Run the checks
After `python run_all.py`:  `python -m pytest -q tests`  (9 checks).

### External test (not part of run_all.py, needs Python 2.7 + Volatility 2)
1. Get the 9 public infected Windows XP images: `cridexmemdump.zip` (https://github.com/Divinemonk/memory_forensics_with_volatility/releases) and the `*.vmem.zip` files in https://github.com/mgoffin/malwarecookbook (chapters 15-17; zip password `infected`). Put the `.vmem` files in one folder. These are memory snapshots only; nothing is executed.
2. Python 2.7 (e.g. `micromamba create -p ./py27 -c conda-forge python=2.7.15 pip`), then `./py27/bin/python -m pip install distorm3==3.4.4 pycryptodome==3.9.9`, and `git clone https://github.com/volatilityfoundation/volatility.git`.
3. `python step11_external_extract.py --images IMG_FOLDER --vol2 volatility/vol.py --py2 ./py27/bin/python`
4. `python step12_external_test.py` then `python step12b_external_explain.py`

**Planned:** adding clean (uninfected) dumps so a false alarm rate can be measured on outside data (see the final report, Section 11).

Steps 5 and 7 take about 10 minutes each on a 2-core laptop (Random Forest grid).


## Words you need
- **Memory dump** = a saved copy of a computer's memory at one moment. One row = one dump.
- **Feature / column** = one number describing a dump.
- **Recall** = share of real malware we catch. **False alarm rate** = share of safe dumps we wrongly flag.
- **Validation part** = data used to check the model. **Test part** = locked until the final model.
- **Split B** = whole malware families are hidden from training, so the model is tested on malware it has never seen.

Outputs: `results/` (numbers as JSON, charts, data dictionary), `data/processed/` (cleaned data and splits).
