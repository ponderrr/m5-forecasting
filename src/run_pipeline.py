"""
M5 LSTM Forecasting - Complete Pipeline Runner
===============================================

This script executes all 8 phases of the M5 LSTM forecasting project:
1. Data Loading & EDA
2. Preprocessing & Feature Engineering
3. Baseline Models
4. LSTM Model Implementation
5. Model Training
6. Evaluation & Visualization
7. Two-Stage Model (Optional)
8. Documentation & Final Report

Usage:
    python src/run_pipeline.py

The script will:
- Execute all phases sequentially
- Log progress to execution_log.txt
- Generate all outputs, models, and visualizations
- Create comprehensive documentation
"""

import os
import sys
from datetime import datetime
import traceback

# Add src directory to path (for running from project root)
src_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(src_dir)
sys.path.insert(0, src_dir)
os.chdir(project_root)

def log_message(message, log_file='execution_log.txt'):
    """Append message to execution log"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {message}\n")
    print(f"[{timestamp}] {message}")

def run_phase(phase_num, phase_name, phase_module):
    """Run a single phase and handle errors"""
    log_message(f"\n{'='*70}")
    log_message(f"STARTING PHASE {phase_num}: {phase_name}")
    log_message(f"{'='*70}\n")
    
    try:
        result = phase_module.main()
        log_message(f"\n✓ PHASE {phase_num} COMPLETED SUCCESSFULLY\n")
        return result, True
    except Exception as e:
        log_message(f"\n✗ PHASE {phase_num} FAILED: {str(e)}")
        log_message(traceback.format_exc())
        return None, False

def main():
    """Run the complete M5 LSTM forecasting pipeline"""
    
    start_time = datetime.now()
    
    # Initialize execution log
    with open('execution_log.txt', 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("       M5 LSTM FORECASTING PROJECT - EXECUTION LOG\n")
        f.write("="*70 + "\n")
        f.write(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*70 + "\n\n")
    
    # Create output directories
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('eda_visualizations', exist_ok=True)
    os.makedirs('evaluation_plots', exist_ok=True)
    
    log_message("Directories created/verified")
    log_message("Starting M5 LSTM Forecasting Pipeline...")
    
    # Track results
    results = {}
    all_success = True
    
    # =========================================================================
    # PHASE 1: Data Loading & EDA
    # =========================================================================
    try:
        import phase1_eda
        phase1_result, success = run_phase(1, "DATA LOADING & EDA", phase1_eda)
        results['phase1'] = phase1_result
        if not success:
            log_message("CRITICAL: Phase 1 failed - cannot continue")
            return
    except Exception as e:
        log_message(f"Failed to import/run Phase 1: {e}")
        log_message(traceback.format_exc())
        return
    
    # =========================================================================
    # PHASE 2: Preprocessing & Feature Engineering
    # =========================================================================
    try:
        import phase2_preprocessing
        phase2_result, success = run_phase(2, "PREPROCESSING & FEATURE ENGINEERING", phase2_preprocessing)
        results['phase2'] = phase2_result
        if not success:
            log_message("CRITICAL: Phase 2 failed - cannot continue")
            return
    except Exception as e:
        log_message(f"Failed to import/run Phase 2: {e}")
        log_message(traceback.format_exc())
        return
    
    # =========================================================================
    # PHASE 3: Baseline Models
    # =========================================================================
    try:
        import phase3_baselines
        phase3_result, success = run_phase(3, "BASELINE MODELS", phase3_baselines)
        results['phase3'] = phase3_result
        if not success:
            log_message("WARNING: Phase 3 failed - continuing anyway")
            all_success = False
    except Exception as e:
        log_message(f"Failed to import/run Phase 3: {e}")
        log_message(traceback.format_exc())
    
    # =========================================================================
    # PHASE 4: LSTM Model Implementation
    # =========================================================================
    try:
        import phase4_lstm_model
        phase4_result, success = run_phase(4, "LSTM MODEL IMPLEMENTATION", phase4_lstm_model)
        results['phase4'] = phase4_result
        if not success:
            log_message("CRITICAL: Phase 4 failed - cannot continue with training")
            return
    except Exception as e:
        log_message(f"Failed to import/run Phase 4: {e}")
        log_message(traceback.format_exc())
        return
    
    # =========================================================================
    # PHASE 5: Model Training
    # =========================================================================
    try:
        import phase5_training
        phase5_result, success = run_phase(5, "MODEL TRAINING", phase5_training)
        results['phase5'] = phase5_result
        if not success:
            log_message("CRITICAL: Phase 5 failed - cannot continue with evaluation")
            return
    except Exception as e:
        log_message(f"Failed to import/run Phase 5: {e}")
        log_message(traceback.format_exc())
        return
    
    # =========================================================================
    # PHASE 6: Evaluation & Visualization
    # =========================================================================
    try:
        import phase6_evaluation
        phase6_result, success = run_phase(6, "EVALUATION & VISUALIZATION", phase6_evaluation)
        results['phase6'] = phase6_result
        if not success:
            log_message("WARNING: Phase 6 failed - continuing anyway")
            all_success = False
    except Exception as e:
        log_message(f"Failed to import/run Phase 6: {e}")
        log_message(traceback.format_exc())
    
    # =========================================================================
    # PHASE 7: Two-Stage Model (Optional)
    # =========================================================================
    try:
        import phase7_two_stage
        phase7_result, success = run_phase(7, "TWO-STAGE MODEL (OPTIONAL)", phase7_two_stage)
        results['phase7'] = phase7_result
        # Phase 7 is optional, don't mark as failure
    except Exception as e:
        log_message(f"Phase 7 skipped or failed (optional): {e}")
    
    # =========================================================================
    # PHASE 8: Documentation & Final Report
    # =========================================================================
    try:
        import phase8_documentation
        phase8_result, success = run_phase(8, "DOCUMENTATION & FINAL REPORT", phase8_documentation)
        results['phase8'] = phase8_result
        if not success:
            log_message("WARNING: Phase 8 failed")
            all_success = False
    except Exception as e:
        log_message(f"Failed to import/run Phase 8: {e}")
        log_message(traceback.format_exc())
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    end_time = datetime.now()
    duration = end_time - start_time
    
    summary = f"""
{'='*70}
              M5 LSTM FORECASTING - PIPELINE COMPLETE
{'='*70}

Total Execution Time: {duration}

Phases Completed:
  Phase 1 (EDA):           {'✓' if 'phase1' in results else '✗'}
  Phase 2 (Preprocessing): {'✓' if 'phase2' in results else '✗'}
  Phase 3 (Baselines):     {'✓' if 'phase3' in results else '✗'}
  Phase 4 (LSTM Model):    {'✓' if 'phase4' in results else '✗'}
  Phase 5 (Training):      {'✓' if 'phase5' in results else '✗'}
  Phase 6 (Evaluation):    {'✓' if 'phase6' in results else '✗'}
  Phase 7 (Two-Stage):     {'✓' if 'phase7' in results and results['phase7'] else '○ (skipped)'}
  Phase 8 (Documentation): {'✓' if 'phase8' in results else '✗'}

{'='*70}
"""
    
    log_message(summary)
    
    if all_success:
        log_message("SUCCESS: All phases completed successfully!")
    else:
        log_message("PARTIAL SUCCESS: Some phases had issues - check logs")
    
    log_message(f"\nAll outputs saved to: outputs/, models/, evaluation_plots/")
    log_message("Review README.md and results_summary.md for project overview")
    log_message("="*70)

if __name__ == "__main__":
    main()
