"""
=============================================================
MAIN RUNNER - Sentiment Analysis Project
Môn: Text Mining
=============================================================
Chạy file này để thực hiện toàn bộ pipeline:
  1. EDA (Exploratory Data Analysis) 
  2. Preprocessing Pipeline
  3. Train Baseline Models (RNN, LSTM)
  4. Evaluate & Compare
=============================================================
Cách chạy: python main.py
=============================================================
"""
import os
import sys
import time

def run_step(step_name, script):
    """Run a step and measure time"""
    print(f"\n{'#'*70}")
    print(f"# STEP: {step_name}")
    print(f"{'#'*70}\n")
    
    start = time.time()
    exit_code = os.system(f'python {script}')
    elapsed = time.time() - start
    
    if exit_code == 0:
        print(f"\n[OK] {step_name} completed in {elapsed:.1f}s")
    else:
        print(f"\n[ERROR] {step_name} failed with exit code {exit_code}")
        print(f"You can run each step separately:")
        print(f"  python eda.py")
        print(f"  python pipeline.py")
        print(f"  python train_baseline.py")
        return False
    return True

if __name__ == '__main__':
    print("=" * 70)
    print("  SENTIMENT ANALYSIS - TEXT MINING PROJECT")
    print("  Dataset: Vietnamese Food Reviews")
    print("=" * 70)
    
    total_start = time.time()
    
    # Step 1: EDA
    if not run_step("EDA - Exploratory Data Analysis", "eda.py"):
        sys.exit(1)
    
    # Step 2: Preprocessing Pipeline
    if not run_step("Data Preprocessing Pipeline", "pipeline.py"):
        sys.exit(1)
    
    # Step 3: Train & Evaluate Baseline Models
    if not run_step("Train & Evaluate Baseline Models", "train_baseline.py"):
        sys.exit(1)
    
    total_time = time.time() - total_start
    
    print(f"\n{'='*70}")
    print(f"  ALL STEPS COMPLETED SUCCESSFULLY!")
    print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"{'='*70}")
    print(f"\nOutput directories:")
    print(f"  eda_output/       - EDA visualizations")
    print(f"  pipeline_output/  - Processed data & vocabulary")
    print(f"  model_output/     - Trained models & evaluation results")
    print(f"\nKey files:")
    print(f"  eda_output/01_label_distribution.png")
    print(f"  eda_output/02_comment_length_distribution.png")
    print(f"  eda_output/04_top_words.png")
    print(f"  eda_output/05_wordclouds.png")
    print(f"  model_output/model_comparison.png")
    print(f"  model_output/SimpleRNN_confusion_matrix.png")
    print(f"  model_output/BiLSTM_confusion_matrix.png")
