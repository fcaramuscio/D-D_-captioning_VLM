"""Batch collation and model training."""

import torch
from transformers import Trainer, TrainingArguments

from dnd_captioning.config import MODEL_OUTPUT_DIR, OUTPUT_DIR


def create_data_collator(processor):
    """Pad text features and batch the image features for multimodal training."""
    def data_collator(features):
        batch = {}
        for key, padding_value in (
            ("input_ids", processor.tokenizer.pad_token_id),
            ("attention_mask", 0),
            ("labels", -100),
            ("mm_token_type_ids", 0),
        ):
            tensors = [torch.as_tensor(feature[key]) for feature in features]
            batch[key] = torch.nn.utils.rnn.pad_sequence(
                tensors,
                batch_first=True,
                padding_value=padding_value,
            )

        batch["pixel_values"] = torch.stack(
            [torch.as_tensor(feature["pixel_values"]) for feature in features]
        )
        batch["image_grid_thw"] = torch.stack(
            [torch.as_tensor(feature["image_grid_thw"]) for feature in features]
        )
        return batch

    return data_collator


def train_model(model, processor, train_dataset, validation_dataset):
    """Configure and run Hugging Face Trainer."""
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        learning_rate=3e-5,
        logging_steps=50,
        save_strategy="epoch",
        eval_strategy="epoch",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=create_data_collator(processor),
    )
    trainer.train()
    trainer.save_model(MODEL_OUTPUT_DIR)
    processor.save_pretrained(MODEL_OUTPUT_DIR)
    return trainer
