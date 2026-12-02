import time
from generator import build_dataset
from distorter import apply_distortions
from evaluator import run_evaluation


def main():
    start_time = time.time()
    print("=" * 55)
    print("  INNODATA VISUAL-EVAL: MULTIMODAL BENCHMARK PIPELINE")
    print("=" * 55)

    # Stage 1: Generate clean financial charts & ground truth
    print("\n[STAGE 1/3] Generating Clean Financial Charts...")
    build_dataset(num_tasks=10)

    # Stage 2: Apply OpenCV distortions (Medium & Hard)
    print("\n[STAGE 2/3] Applying OpenCV Stress-Test Distortions...")
    apply_distortions()

    # Stage 3: Evaluate Vision Models (Gemini 2.5 Flash vs Llama 4 Scout)
    print("\n[STAGE 3/3] Running Multi-Model Vision Evaluation...")
    run_evaluation()

    elapsed = time.time() - start_time
    print("\n" + "=" * 55)
    print(f"  PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.1f} SECONDS!")
    print("  Check 'results/evaluation_report.json' for full details.")
    print("=" * 55)


if __name__ == "__main__":
    main()