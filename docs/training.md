# Training the detector

Both models are trained and have been run on our clips. Test scores are in `runs/results_test.md`, weights are in
`runs/train/<model>/weights/best.pt`, and annotated videos are in `runs/predict/`. Training refuses to overwrite a
finished run, so pass `--name` to start a new one.

## Run it in VS Code
Open the `PitchLens` folder, then **Terminal > Run Task** and pick a task. Or use the terminal:

| Step | Command |
|---|---|
| 1. Train the players model | `.venv\Scripts\python pipeline\scripts\train.py players` |
| 2. Train the ball model | `.venv\Scripts\python pipeline\scripts\train.py ball` |
| 3. Score both on the test clips | `.venv\Scripts\python pipeline\scripts\evaluate.py` |
| 4. Run on your clips | `.venv\Scripts\python pipeline\scripts\predict.py clips` |

Train one model at a time. A one-epoch trial on this laptop (RTX 5050, 8 GB) peaked at 4.8 GB of GPU memory.
Epochs took roughly 10 to 25 s for players and 50 s for ball, so 100 epochs is up to about 45 minutes and
85 minutes. Training stops early after 25 epochs without improvement.

**Step 4:** put videos in `clips/` first. Annotated copies go to `runs/predict/`. Useful options:
`--start 60 --seconds 20` for part of a video, `--conf` and `--ball-conf` for thresholds, and
`--pretrained` to see the untrained model on the same clip.

## Second round: German data plus SoccerNet
The data is downloaded and combined. Run these in order from **Terminal > Run Task**, one at a time:

| Task | Command | Time on this laptop |
|---|---|---|
| v2 1. Train players model | `.venv\Scripts\python pipeline\scripts\train.py players_v2 --epochs 30` | about 2 h 15 min |
| v2 2. Train ball model | `.venv\Scripts\python pipeline\scripts\train.py ball_v2 --epochs 30` | up to about 2 h 45 min |
| v2 3. Compare old and new models | `.venv\Scripts\python pipeline\scripts\evaluate.py --v2` | a few minutes |
| v2 4. Run on my clips | `.venv\Scripts\python pipeline\scripts\predict.py clips --v2` | |
| Run on my clips, v1 players with v2 ball | `.venv\Scripts\python pipeline\scripts\predict.py clips --mix` | |

Times are estimates from a short trial. If training is interrupted, use the matching **v2 Resume** task. New weights,
scores (`runs/results_test_v2.md`) and videos (`*_trained_v2.mp4`) never overwrite the first round.

SoccerNet Game State 2025 (`SoccerNet/SN-GSR-2025`, listed as GPL-3.0) is 1920x1080 broadcast video. We keep one frame
per second for training. Check the rights to the footage before any commercial use.

| Split | SoccerNet matches | Player images | Ball images |
|---|---|---|---|
| Train | 2, 4, 6, 9 | 2,512 (262 German) | 3,150 (900 German) |
| Validation | 3 | 200 (32 German) | 330 (162 German) |
| Test | 5 | 285 | 285 |

The German test split is unchanged and scored separately, so results stay comparable with the first round.
Training now has 1,537 goalkeepers instead of 212, and 146 ball images without a ball instead of none.
It is still only four extra matches, so frames within a match look alike.

To rebuild it: `pipeline\scripts\get_soccernet.py` (about 1 GB, safe to rerun), then `pipeline\scripts\prepare_v2.py`.

## While it trains
- `runs/train/<model>/results.csv` updates every epoch. Plots appear there when training ends.
- **Healthy:** `box_loss` and `cls_loss` fall, and validation `mAP50` rises then flattens.
- **Overfitting:** training loss keeps falling while validation `mAP50` drops. `best.pt` keeps the best epoch.
- **Out of memory:** add `--batch 2`. Keep `--imgsz 1280`, because the ball is only about 12 px wide.
- **Interrupted:** add `--resume`, or use the Resume tasks.
- **Second experiment:** pass `--name players_v2`. Evaluate and predict read the `players` and `ball`
  folders, so rename the winner to use it.

Settings live in `configs/detector.yaml`.

## The datasets
Both are open Hugging Face copies of Roboflow datasets, listed as CC BY 4.0. The frames are 1920x1080 stills from
professional German matches, filmed by one high, wide, panning camera near the halfway line. Labels are YOLO boxes.
Each frame has a "SCOUTINGFEED" watermark and a black bar over the scoreboard.

| | Players | Ball |
|---|---|---|
| Source | `martinjolif/football-player-detection` | `martinjolif/football-ball-detection` |
| Images | 372 from 15 clips | 1,237 from 14 clips |
| Labels | 7,428 players, 863 referees, 288 goalkeepers, 327 balls | 1,237 balls, exactly one per image |
| Typical size | Players about 24x54 px | Ball about 12x12 px |

"Referee" includes the assistants on the touchline. Coaches, substitutes and staff are not labelled, so the model
should learn to ignore them.

### Our split
The published splits put frames from the same clips in both train and test, which inflates scores. We split by
clip, and the held-out clips come from stadiums that (checked by eye) are not in training.

| Split | Stadiums | Player images | Ball images |
|---|---|---|---|
| Train | Dortmund, Stuttgart, Mainz, Cologne | 262 | 900 |
| Validation | Union Berlin | 32 | 162 |
| Test | Mönchengladbach, Bielefeld | 78 | 175 |

### Baseline to beat
Pretrained YOLO11s on the test split, confidence 0.25, IoU 0.5:

| Objects | AP50 | Precision | Recall |
|---|---|---|---|
| People (all roles merged) | 0.827 | 0.798 | 0.932 |
| Ball | 0.565 | 0.874 | 0.434 |

It cannot separate players, goalkeepers and referees at all.

### Known weaknesses
- Few goalkeepers: 212 in training and 48 in test, so that score will be noisy.
- Every ball image contains a ball. The model never sees a frame without one, so expect false balls.
- One league and one camera style. Expect lower quality on other footage.

## Set up from scratch
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e "pipeline[dev]"
.venv\Scripts\python pipeline\scripts\get_data.py
.venv\Scripts\python pipeline\scripts\prepare_data.py
```
