# Recycling Game

Pygame sorting game for comparing **keyboard** vs **Gesture** controls. Modes **3** and **4** add an optional AI hint (highlighted bin + confidence %).

## How to play

Grab trash on the conveyor and drop it in the matching bin. Training round (10 items) then test round (20 items); bin order changes each round.

**Keys (title screen):** **1** keyboard · **2** gesture · **3** keyboard + AI · **4** gesture + AI · **Escape** end session or quit

**Keyboard:** arrows move, Space grab/release. **Gesture:** move hand; closed fist grab, open release (MediaPipe in a thread).

## Run

```bash
pip install -r requirements.txt
python -m src.main
```

## AI modes (3 and 4)

Needs TensorFlow and a trained model. Install ML deps, add images under `assets/trash/<class>/` for every class in `src/models.py`, then:

```bash
pip install -r requirements-ml.txt
python scripts/train_trash_cnn.py
```

Outputs `models/trash_cnn.keras` and `models/trash_label_map.json`. Modes **3** and **4** load the model on the menu first (HUD shows progress); the session starts only after load succeeds. Optional env: `TRASH_CNN_MODEL_PATH`, `TRASH_CNN_LABEL_MAP_PATH`, `TRASH_CNN_INPUT_SIZE` (see `src/config.py`).

## Assets

Put images (e.g. `.jpg`, `.png`, `.webp`) in `assets/trash/<plastic|metal|glass|biological|battery|paper|cardboard|clothes>/`, plus `assets/bin/`, `assets/hands/open/`, `assets/hands/grab/`. Missing art uses simple colored placeholders.

## Logs

Writes to `logs/`: `{session}_items.csv` (one row per item: grabbed, grab duration, dropped correctly; in AI modes also `ai_correct` and `ai_confidence`) plus `sessions.csv` (session id, mode, duration, item count).
