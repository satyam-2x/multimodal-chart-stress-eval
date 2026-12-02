"""
Stage 3: Multi-Model Vision Evaluation & Failure Diagnostics
------------------------------------------------------------
Evaluates Vision-Language Models (VLMs) across Clean, Medium, and Hard chart
distortions and categorizes every failure (OCR/Reasoning vs. API Infrastructure).
"""

import os
import re
import json
import time
from dotenv import load_dotenv
from PIL import Image
from google import genai
from google.genai import types

# Load GEMINI_API_KEY from .env file
load_dotenv()

# Initialize Gemini client with a 60-second timeout for multimodal requests
gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=60000),
)

os.makedirs("results", exist_ok=True)


def find_working_vision_models() -> list:
    """Verifies candidate multimodal models with a lightweight ping and returns up to 2 active models."""
    candidates = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.8-flash",
    ]

    working = []
    print("[*] Checking active multimodal models...")
    for model_name in candidates:
        try:
            resp = gemini_client.models.generate_content(
                model=model_name,
                contents="Reply with just the number 1.",
            )
            if resp and resp.text:
                print(f"    [+] READY: {model_name}")
                working.append(model_name)
                if len(working) == 2:
                    break
        except Exception as e:
            err_short = str(e).splitlines()[0][:80]
            print(f"    [-] SKIP:  {model_name} ({err_short})")
        time.sleep(0.5)

    return working


def extract_number(text: str):
    """Extracts the final integer answer (including negative numbers) from model output."""
    if not text:
        return None
    matches = re.findall(r"-?\d+", text.replace(",", ""))
    return int(matches[-1]) if matches else None


def classify_failure(passed: bool, pred, raw_text: str) -> str:
    """Classifies failed predictions into Infrastructure, Parsing, or OCR/Reasoning errors."""
    if passed:
        return "NONE"
    if pred is None and "Error:" in str(raw_text):
        return "API_INFRA_ERROR (503/Timeout)"
    if pred is None:
        return "PARSING_ERROR (No integer found)"
    return "OCR_OR_REASONING_ERROR (Wrong calculation)"


def ask_vision_model(model_name: str, image_path: str, question: str) -> str:
    """Sends a resized chart image and question to a VLM with one automatic retry on transient errors."""
    img = Image.open(image_path)
    img.thumbnail((800, 800))  # Resize image to reduce upload latency while keeping text readable
    prompt = f"{question}\nGive a very short calculation and end with the final integer answer."

    for attempt in range(2):
        try:
            response = gemini_client.models.generate_content(
                model=model_name,
                contents=[img, prompt],
            )
            return response.text.strip()
        except Exception as e:
            # Retry once on temporary server overload (503/504/429) or timeout
            if any(code in str(e).lower() for code in ["503", "504", "429", "timed out"]) and attempt == 0:
                time.sleep(3)
                continue
            raise e


def run_evaluation():
    """Runs the benchmark across Clean, Medium, and Hard tiers and saves results to JSON."""
    models = find_working_vision_models()
    if len(models) < 2:
        print(f"\n[!] Found only {len(models)} working model(s): {models}. Check GEMINI_API_KEY in .env.")
        return

    # Load first 5 tasks (15 images total across 3 difficulty tiers)
    with open("dataset/tasks.json", "r") as f:
        tasks = json.load(f)[:5]

    levels = ["clean", "medium", "hard"]
    scores = {m: {"clean": 0, "medium": 0, "hard": 0} for m in models}
    detailed_logs = []

    print(f"\nStarting evaluation across {len(tasks)} tasks ({len(tasks) * 3} images total)...")
    print(f"Comparing: {models[0]} vs {models[1]}\n")

    for task in tasks:
        task_id = task["task_id"]
        question = task["question"]
        ground_truth = task["ground_truth"]

        for level in levels:
            img_path = task[f"{level}_image"]
            results = {}

            # Query each model on the current chart difficulty level
            for m in models:
                try:
                    raw = ask_vision_model(m, img_path, question)
                    ans = extract_number(raw)
                    passed = ans == ground_truth
                except Exception as e:
                    print(f"  [!] {m} Error on Task {task_id} ({level}): {str(e)[:100]}")
                    raw, ans, passed = f"Error: {e}", None, False

                reason = classify_failure(passed, ans, raw)
                if passed:
                    scores[m][level] += 1
                results[m] = (ans, passed, reason)

            m1_ans, m1_pass, m1_reason = results[models[0]]
            m2_ans, m2_pass, m2_reason = results[models[1]]

            print(
                f"Task {task_id:02d} [{level.upper():6s}] | Truth: {ground_truth:4d} | "
                f"Model-1: {str(m1_ans):5s} ({'PASS' if m1_pass else m1_reason}) | "
                f"Model-2: {str(m2_ans):5s} ({'PASS' if m2_pass else m2_reason})"
            )

            # Record per-image predictions and failure reasons
            detailed_logs.append({
                "task_id": task_id,
                "difficulty": level,
                "ground_truth": ground_truth,
                f"{models[0]}_pred": m1_ans,
                f"{models[0]}_pass": m1_pass,
                f"{models[0]}_reason": m1_reason,
                f"{models[1]}_pred": m2_ans,
                f"{models[1]}_pass": m2_pass,
                f"{models[1]}_reason": m2_reason,
            })

            time.sleep(1.5)  # Brief delay to avoid hitting per-minute rate limits

    # Compute percentage accuracy per difficulty tier
    total = len(tasks)
    summary = {
        m: {lvl: f"{(count / total) * 100:.1f}%" for lvl, count in lvl_scores.items()}
        for m, lvl_scores in scores.items()
    }

    report = {"models": models, "summary": summary, "details": detailed_logs}
    with open("results/evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== FINAL ACCURACY SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nFull report saved to results/evaluation_report.json")


if __name__ == "__main__":
    run_evaluation()