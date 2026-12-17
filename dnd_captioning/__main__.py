"""Run the complete dataset-to-evaluation pipeline with ``python -m dnd_captioning``."""

from dnd_captioning.data import load_and_split_dataset
from dnd_captioning.evaluation import calculate_metrics, generate_predictions
from dnd_captioning.model import load_model, load_processor
from dnd_captioning.preprocessing import preprocess_splits
from dnd_captioning.training import train_model
from dnd_captioning.visualization import show_predictions


def main() -> None:
    splits = load_and_split_dataset()
    processor = load_processor()
    train_dataset, validation_dataset, test_dataset, test_images = preprocess_splits(
        splits,
        processor,
    )

    model = load_model()
    train_model(model, processor, train_dataset, validation_dataset)

    predictions, references = generate_predictions(model, processor, test_dataset)
    calculate_metrics(predictions, references)
    show_predictions(test_images, predictions, references)


if __name__ == "__main__":
    main()
