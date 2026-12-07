"""Run all steps in order:  python run_all.py"""
import os, subprocess, sys
os.makedirs("results/figures", exist_ok=True); os.makedirs("data/processed", exist_ok=True)
for step in ["step1_check_data.py", "step2_explore_data.py", "step3_prepare_and_split.py", "step4_logistic_regression.py",
             "step5_compare_models.py", "step6_error_analysis.py", "step7_generalization.py",
             "step8_adversarial.py", "step9_shap_stability.py", "step10_error_figure.py",
             "step13_final_checks.py", "step14_workflow_figure.py", "step15_eda_figure.py"]:
    print("\n=== " + step + " ===", flush=True)
    if subprocess.run([sys.executable, step]).returncode != 0:
        sys.exit(step + " failed")
print("\nDone!")
