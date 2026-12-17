"""Qualitative inspection of generated captions."""

import random

import matplotlib.pyplot as plt


def show_predictions(images, predictions: list[str], references: list[str]) -> None:
    """Display up to 100 random test images with their captions."""
    indices = random.sample(range(len(predictions)), min(100, len(predictions)))
    for index in indices:
        plt.figure(figsize=(5, 5))
        plt.imshow(images[index])
        plt.axis("off")
        plt.show()

        print(f"Example {index}")
        print("Ground truth:", references[index])
        print("Prediction:", predictions[index])
        print("-" * 50)
