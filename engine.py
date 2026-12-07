from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ["no-damage", "minor-damage", "major-damage", "destroyed"]
DISPLAY = ["No damage", "Minor damage", "Major damage", "Destroyed"]
REVIEW_THRESHOLD = 0.75
