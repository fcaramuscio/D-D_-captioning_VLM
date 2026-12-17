"""Image/text preprocessing for the multimodal model."""

from datasets import DatasetDict

from dnd_captioning.config import CAPTION_PROMPT, IMAGE_SIZE, MAX_SEQUENCE_LENGTH


def _user_message() -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": CAPTION_PROMPT},
            ],
        }
    ]


def preprocess_train(example: dict, processor) -> dict:
    """Prepare a supervised example and mask prompt tokens from the loss."""
    image = example["image"].convert("RGB").resize(IMAGE_SIZE)
    messages = _user_message()
    full_messages = messages + [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": example["text"]}],
        }
    ]

    prompt_text = processor.apply_chat_template(messages, tokenize=False)
    full_text = processor.apply_chat_template(full_messages, tokenize=False)
    prompt_inputs = processor(images=image, text=prompt_text, return_tensors="pt")
    full_inputs = processor(
        images=image,
        text=full_text,
        truncation=True,
        max_length=MAX_SEQUENCE_LENGTH,
        return_tensors="pt",
    )

    input_ids = full_inputs["input_ids"].squeeze(0)
    labels = input_ids.clone()
    prompt_length = prompt_inputs["input_ids"].shape[1]
    labels[:prompt_length] = -100
    labels[labels == processor.tokenizer.pad_token_id] = -100

    inputs = {key: value.squeeze(0) for key, value in full_inputs.items()}
    inputs["labels"] = labels
    return inputs


def preprocess_test(example: dict, processor) -> dict:
    """Prepare model inputs for generation while retaining the reference text."""
    image = example["image"].convert("RGB")
    prompt_text = processor.apply_chat_template(_user_message(), tokenize=False)
    inputs = processor(images=image, text=prompt_text, return_tensors="pt")
    return {key: value.squeeze(0) for key, value in inputs.items()}


def preprocess_splits(splits: DatasetDict, processor):
    """Transform all splits and preserve test images for qualitative review."""
    train_dataset = splits["train"].map(
        lambda example: preprocess_train(example, processor),
        remove_columns=splits["train"].column_names,
    )
    validation_dataset = splits["validation"].map(
        lambda example: preprocess_train(example, processor),
        remove_columns=splits["validation"].column_names,
    )

    test_images = splits["test"]["image"]
    test_dataset = splits["test"].map(
        lambda example: preprocess_test(example, processor),
        remove_columns=["image"],
    )
    return train_dataset, validation_dataset, test_dataset, test_images
