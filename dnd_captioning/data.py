"""Dataset loading, exploration, filtering, and train/validation/test splits."""

import re
from collections import Counter

from datasets import DatasetDict, load_dataset

from dnd_captioning.config import (
    DATASET_NAME,
    GENDERS_KEYWORDS,
    RANDOM_SEED,
    RACES_KEYWORDS,
    WEAPONS_KEYWORDS,
)


def explore_dataset(texts: list[str]) -> None:
    """Print a quick overview of race, gender, and weapon terms in captions."""
    discovered_races = []
    for text in texts:
        match = re.search(r"d&d character,\s*([a-z\-]+)", text.lower())
        if match:
            discovered_races.append(match.group(1))

    race_counts = Counter(discovered_races)
    print(f"Total images analyzed: {len(texts)}")
    print(f"Unique race combinations found: {len(race_counts)}")
    for label, count in race_counts.most_common():
        print(f"{label}: {count}")

    races_pattern = "|".join(RACES_KEYWORDS)
    discovered_genders = []
    discovered_weapons = []
    for text in texts:
        text_lower = text.lower()
        gender_match = re.search(
            rf"\b({races_pattern})\b\s+(?:a\s+|an\s+|the\s+|some\s+|two\s+)?([a-z\-]+)",
            text_lower,
        )
        if gender_match:
            discovered_genders.append(gender_match.group(2))

        weapon_match = re.search(
            r"\b(?:holding|wielding|carrying|with|armed with)"
            r"\s+(?:a\s+|an\s+|the\s+|some\s+|two\s+)?([a-z\-]+)",
            text_lower,
        )
        if weapon_match:
            discovered_weapons.append(weapon_match.group(1))

    print("\nPotential gender/class terms:")
    for label, count in Counter(discovered_genders).most_common():
        print(f"{label}: {count}")
    print("\nPotential weapon/object terms:")
    for label, count in Counter(discovered_weapons).most_common():
        print(f"{label}: {count}")


def strict_data_filter(example: dict[str, str]) -> bool:
    """Keep captions that mention a known race, gender, and weapon."""
    text_lower = example["text"].lower()
    has_race = any(race in text_lower for race in RACES_KEYWORDS)
    has_gender = any(
        re.search(r"\b" + re.escape(gender) + r"\b", text_lower)
        for gender in GENDERS_KEYWORDS
    )
    has_weapon = any(
        re.search(r"\b" + re.escape(weapon) + r"\b", text_lower)
        for weapon in WEAPONS_KEYWORDS
    )
    return has_race and has_gender and has_weapon


def extract_race_label(example: dict[str, str]) -> dict[str, str]:
    """Return the first recognized race in a caption for stratified splitting."""
    text_lower = example["text"].lower()
    for race in RACES_KEYWORDS:
        if race in text_lower:
            return {"race_label": race}
    return {"race_label": "unknown"}


def load_and_split_dataset() -> DatasetDict:
    """Download, filter, and split the dataset with a fixed random seed."""
    dataset = load_dataset(DATASET_NAME)["train"].shuffle(seed=RANDOM_SEED)
    print("Dataset structure:", dataset)
    print("Features:", dataset.features)
    explore_dataset([example["text"] for example in dataset])

    print(f"Original dataset: {len(dataset)} images")
    clean_dataset = dataset.filter(strict_data_filter)
    print(f"Filtered dataset: {len(clean_dataset)} images")
    clean_dataset = clean_dataset.map(extract_race_label)
    clean_dataset = clean_dataset.class_encode_column("race_label")

    first_split = clean_dataset.train_test_split(
        test_size=0.2,
        seed=RANDOM_SEED,
        stratify_by_column="race_label",
    )
    second_split = first_split["test"].train_test_split(
        test_size=0.5,
        seed=RANDOM_SEED,
    )

    splits = DatasetDict(
        {
            "train": first_split["train"].remove_columns("race_label"),
            "validation": second_split["train"].remove_columns("race_label"),
            "test": second_split["test"].remove_columns("race_label"),
        }
    )
    print("Final dataset splits:", splits)
    return splits
