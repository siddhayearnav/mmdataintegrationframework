"""Code of the damaged-data test. Run everything from the damaged-data-test folder, for example: python -m damaged.train ours_hurt 0

Working files go to cache/, raw/, preds/, runs/, runs_film/ and film/ in that folder. None of them are in the repository.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SLEEP_STUDY, FILM_STUDY = REPO / "sleep-study", REPO / "film-study"
sys.path[:0] = [str(SLEEP_STUDY), str(FILM_STUDY), str(FILM_STUDY / "scripts")]
