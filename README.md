# PitchLens: player tracking and tactical replay

PitchLens aims to turn single-camera football footage into player positions in metres, tactical metrics and an
interactive 2D replay in the browser.

**Status (December 2026):** detection is built, trained and evaluated. Tracking and team colours are built and
checked by eye, but not scored yet. Pitch mapping works from hand-marked points and has been measured in metres on one clip and checked by eye on three more.
Metrics and the replay viewer are designed but not built.
Everything below is marked as done or planned.

## Scope

**Input:** one wide, high match camera, the kind used for tactical and scouting video. No GPS, no multi-camera rig.

**Output:**
- Players, goalkeepers, referees and the ball found in every frame
- A stable identity and team for each player
- Positions on a standard pitch, in metres
- Metrics such as distance, sprints, heatmaps, team shape, space control and possession
- A web replay with the video and a 2D pitch in sync

**Out of scope for now:** live processing, player names or face recognition, and event data such as passes and shots.

## Pipeline

![Pipeline: match video, detection, tracking, teams and pitch mapping are built. Metrics, JSON export and web replay are planned.](docs/pipeline.svg)

| Stage | Approach | Status |
|---|---|---|
| Detection | Two fine-tuned YOLO11s models at 1280 px: one for people and roles, one for the ball | Done |
| Tracking | BoT-SORT (ByteTrack plus camera motion), a role vote over each track, and a single cleaned-up ball path | Built, not scored |
| Teams | KMeans on shirt colours, sampled over each track, leaving out anyone who matches neither team | Built, not scored |
| Pitch mapping | Homography from points marked on one frame, carried along with optical flow and corrected on the painted lines | Built, checked on four clips |
| Metrics | Distance, speed, sprints, heatmaps, team shape, space control, possession | Planned |
| Export | Versioned JSON, so the viewer never runs a model | Planned |
| Viewer | Next.js and Canvas, video and pitch in sync, usable on mobile | Planned |

**Why two detectors?** The open ball dataset labels only the ball. Merging it with the player data would teach the
model that every player in those images is background.

## Results so far

Precision and recall are at confidence 0.25 and IoU 0.5. "Pretrained" is YOLO11s before any fine-tuning.

### Unseen stadiums, similar camera
German league frames from two stadiums that, checked by eye, are not in the training data.

| Objects | Model | AP50 | Precision | Recall |
|---|---|---|---|---|
| People, all roles | Pretrained | 0.827 | 0.798 | 0.932 |
| People, all roles | **PitchLens** | **0.992** | **0.979** | **0.989** |
| Ball | Pretrained | 0.565 | 0.874 | 0.434 |
| Ball | **PitchLens** | **0.905** | **0.742** | **0.903** |

| Role | Player | Referee | Goalkeeper |
|---|---|---|---|
| mAP50 | 0.983 | 0.895 | 0.820 |

The goalkeeper score rests on only 48 labelled examples.

### A different broadcast source
The same models on one SoccerNet match (285 frames), with no training on SoccerNet.

| Objects | Model | AP50 | Precision | Recall |
|---|---|---|---|---|
| People, all roles | Pretrained | 0.855 | 0.853 | 0.889 |
| People, all roles | PitchLens | 0.875 | 0.899 | 0.888 |
| Ball | Pretrained | 0.291 | 0.440 | 0.407 |
| Ball | PitchLens | 0.116 | 0.279 | 0.231 |

Finding people carries over reasonably well. The ball does not: the fine-tuned ball model does worse here than the
pretrained one, so it has adapted too closely to one style of footage. Fixing that is the next step.

### How the evaluation avoids flattering itself
The published splits of the German datasets put frames from the same clips in both training and test. PitchLens
re-splits them by source clip, with held-out stadiums, and keeps SoccerNet splits separate by match.

## Limitations
- No tactical metrics exist yet, and tracking accuracy has not been measured.
- Pitch mapping needs a few clicks per clip, assumes a 105 x 68 m pitch, and has been measured in metres on one clip and checked by eye on three more.
- A person who leaves the picture and returns gets a new ID.
- The first models learned from one league and one camera style.
- Each training image for the ball contains a ball, so the model can report one when none is visible. White boots and
  small pitch-side objects have been mistaken for it.
- Goalkeepers and staff are sometimes given the wrong role.
- With a single camera, players who are out of view or hidden cannot be observed. Later stages will mark estimated
  positions as estimated.

## Roadmap
- [x] Leak-free data splits, training, evaluation and video inference for detection
- [x] Second dataset from SoccerNet: four matches for training, one for validation, one for test
- [ ] Retrain both detectors on the combined data and compare on both test sets
- [x] Tracking with stable roles, and ball clean-up
- [x] Team assignment from shirt colours
- [x] Pitch mapping from marked points
- [ ] JSON schema and export, with a first web replay
- [ ] Metrics in metres, with player and team views
- [ ] Automatic pitch mapping from detected keypoints
- [ ] Possession estimate
- [ ] Full evaluation: tracking (HOTA, IDF1), pitch mapping error in metres, and possession against hand labels

## Run it

Needs Python 3.11 or newer. Developed on Windows with an 8 GB NVIDIA GPU.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e "pipeline[dev]"

.venv\Scripts\python pipeline\scripts\get_data.py
.venv\Scripts\python pipeline\scripts\prepare_data.py
.venv\Scripts\python pipeline\scripts\train.py players
.venv\Scripts\python pipeline\scripts\train.py ball
.venv\Scripts\python pipeline\scripts\evaluate.py
.venv\Scripts\python pipeline\scripts\predict.py path\to\clip.mp4
.venv\Scripts\python pipeline\scripts\track.py path\to\clip.mp4
.venv\Scripts\python pipeline\scripts\mark_pitch.py path\to\clip.mp4
.venv\Scripts\python pipeline\scripts\map_pitch.py path\to\clip.mp4
```

Run the tests with `.venv\Scripts\python -m pytest pipeline`. Settings are in
[configs/detector.yaml](configs/detector.yaml), and [docs/training.md](docs/training.md) covers the datasets, splits
and training in detail. [docs/tracking.md](docs/tracking.md) explains
the tracking and team stages, and [docs/pitch_mapping.md](docs/pitch_mapping.md) the step to metres.

```
configs/    data, split and training settings, and marked pitch points
docs/       training and dataset notes
pipeline/   Python package, command-line scripts and tests
```

Datasets, trained weights and match footage are not in this repository.

## Data and credits
- [football-player-detection](https://huggingface.co/datasets/martinjolif/football-player-detection) and
  [football-ball-detection](https://huggingface.co/datasets/martinjolif/football-ball-detection), listed as CC BY 4.0
- [SoccerNet Game State Reconstruction 2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025), listed as GPL-3.0
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), AGPL-3.0
- The replay idea was inspired by [pitch-replay](https://github.com/Sujar-Henry/pitch-replay). No code was copied from it.
