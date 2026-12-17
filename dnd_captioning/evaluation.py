"""Generate captions and calculate BLEU/ROUGE metrics."""

import evaluate
import torch

from dnd_captioning.config import MAX_NEW_TOKENS


def generate_predictions(model, processor, test_dataset):
    """Generate one caption per test example and collect reference captions."""
    model.eval()
    predictions = []
    references = []

    for example in test_dataset:
        inputs = {
            key: torch.as_tensor(example[key]).unsqueeze(0).to(model.device)
            for key in (
                "input_ids",
                "attention_mask",
                "pixel_values",
                "image_grid_thw",
                "mm_token_type_ids",
            )
        }
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.2,
                eos_token_id=processor.tokenizer.eos_token_id,
            )

        generated_tokens = output[0][inputs["input_ids"].shape[-1]:]
        caption = processor.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )
        caption = caption.replace("<think>", "").replace("</think>", "").strip()
        predictions.append(caption)
        references.append(example["text"])

    return predictions, references


def calculate_metrics(predictions: list[str], references: list[str]) -> dict:
    """Calculate corpus BLEU and ROUGE scores for generated captions."""
    bleu = evaluate.load("bleu")
    bleu_score = bleu.compute(
        predictions=predictions,
        references=[[reference] for reference in references],
    )
    rouge = evaluate.load("rouge")
    rouge_score = rouge.compute(
        predictions=predictions,
        references=references,
    )
    metrics = {"bleu": bleu_score, "rouge": rouge_score}
    print("BLEU:", bleu_score)
    print("ROUGE:", rouge_score)
    return metrics
