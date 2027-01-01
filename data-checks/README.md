# Checks of the sentiment data

Done before any model was trained, to see whether CMU-MOSI and CMU-MOSEI can be trusted.

| File | What it does |
|---|---|
| `check_dataset.py` | Sizes, labels against the label file, broken values, and overlap between training, validation and test |
| `find_repeated_text.py` | Clips whose words appear in more than one split |
| `find_repeated_videos.py` | Videos uploaded twice under different IDs |
| `safe_loader.py` | Opens the feature file without letting it run code |
| `mosi_output.txt`, `mosei_output.txt` | What `check_dataset.py` printed |

**What came out.** MOSI passed every check, and the study uses MOSI. MOSEI has a few videos that were uploaded twice under different IDs
and sit in both training and test, which a check of the IDs alone does not show.
