"""
Stage 2: Adversarial Image Stress-Testing (OpenCV Distortions)
--------------------------------------------------------------
Applies controlled visual degradations (Medium and Hard tiers) to clean charts
using rotation skew, sensor noise, Gaussian blur, and contrast reduction.
"""

import json
import cv2
import numpy as np


def rotate_image(image, angle: float):
    """Rotates the image around its center with a white border to prevent clipping."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderValue=(255, 255, 255))


def add_noise(image, intensity: int = 15):
    """Adds uniform pixel noise to simulate sensor grain or scan artifacts."""
    noise = np.random.randint(-intensity, intensity + 1, image.shape, dtype=np.int16)
    noisy_img = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy_img


def apply_distortions():
    """Generates Medium and Hard distorted variants for each clean chart in tasks.json."""
    with open("dataset/tasks.json", "r") as f:
        tasks = json.load(f)

    for task in tasks:
        clean_path = task["clean_image"]
        task_id = task["task_id"]
        img = cv2.imread(clean_path)

        # Medium tier: slight rotation skew + mild sensor noise
        med_img = rotate_image(img, angle=8)
        med_img = add_noise(med_img, intensity=12)
        med_path = f"dataset/images/task_{task_id}_medium.png"
        cv2.imwrite(med_path, med_img)

        # Hard tier: steeper counter-rotation + Gaussian blur + low contrast fade
        hard_img = rotate_image(img, angle=-16)
        hard_img = cv2.GaussianBlur(hard_img, (5, 5), 0)
        hard_img = cv2.convertScaleAbs(hard_img, alpha=0.75, beta=40)
        hard_path = f"dataset/images/task_{task_id}_hard.png"
        cv2.imwrite(hard_path, hard_img)

        task["medium_image"] = med_path
        task["hard_image"] = hard_path
        print(f"[+] Task {task_id}: Created Medium & Hard versions")

    with open("dataset/tasks.json", "w") as f:
        json.dump(tasks, f, indent=2)

    print("\nAll distorted images generated and tasks.json updated!")


if __name__ == "__main__":
    apply_distortions()