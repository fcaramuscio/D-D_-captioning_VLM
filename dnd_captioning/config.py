"""Project configuration and dataset label vocabularies."""

DATASET_NAME = "0xJustin/Dungeons-and-Diffusion"
MODEL_NAME = "Qwen/Qwen3.5-0.8B"
OUTPUT_DIR = "./results"
MODEL_OUTPUT_DIR = "./qwen_caption_lora"
RANDOM_SEED = 42
IMAGE_SIZE = (336, 336)
MAX_SEQUENCE_LENGTH = 256
MAX_NEW_TOKENS = 100

RACES_KEYWORDS = [
    "human", "tiefling", "elf", "orc", "drow", "tabaxi",
    "dragonborn", "dwarf", "firbolg", "goblin", "gnome",
    "kobold", "halfling", "air genasi", "aasimar", "goliath",
    "fire genasi", "water genasi", "kenku", "centaur", "earth genasi",
]

GENDERS_KEYWORDS = [
    "woman", "man", "female", "male", "girl", "boy", "women", "men",
]

WEAPONS_KEYWORDS = [
    "sword", "swords", "bow", "axe", "axes", "gun", "rifle",
    "staff", "spear", "knife", "shield", "wand", "hammer",
]

CAPTION_PROMPT = """Describe the D&D character in one sentence.

Include clearly:
- race (e.g. human, elf, orc, dwarf, tiefling, dragonborn)
- gender (male or female)
- main weapon (e.g. sword, axe, bow, staff)

Example:
D&D Character, human female holding a sword

Be concise and precise. Do not add extra text. Do not include reasoning."""
