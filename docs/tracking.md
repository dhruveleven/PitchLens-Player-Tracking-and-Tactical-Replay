# Tracking

`.venv\Scripts\python pipeline\scripts\track.py clips\my_clip.mp4`, or the task **5. Track my clips** for every clip.
It uses the first-round `players` and `ball` models and writes two files per clip to `runs/track/`:
- `<clip>.mp4`: each person with an ID, coloured by role. The ball is yellow when detected, white when estimated.
- `<clip>.json`: the same data per frame, plus the camera movement, for the later stages.

Rerunning a clip replaces both files. Settings are under `tracking` in `configs/detector.yaml`.

## How it works
**First pass, frame by frame**
1. Detect people at a low threshold (0.1), so half-hidden people are not lost.
2. Measure how the camera moved, using sparse optical flow.
3. Predict where each known person should be now (Kalman filter), corrected for the camera.
4. Match predictions to detections by box overlap (IoU): confident detections first, then weak ones. New IDs need 0.4.
5. Find the grass and the near touchline, and drop ball candidates outside them.
6. Start again with new IDs when the colour histogram jumps, which means a camera cut.

**Second pass, over the whole clip**
1. Each track gets its most common role, weighted by confidence.
2. Tracks under 0.4 s are dropped, and so are "players" who are mostly beyond the near touchline.
3. Dynamic programming picks the most believable ball path: limited speed, and a ball that never moves counts for less.
4. Gaps of up to 0.5 s in the ball path are filled by linear interpolation and marked `estimated`.

## Known limits
- No ID accuracy has been measured (HOTA, IDF1). It has only been checked by eye.
- Someone who leaves the picture, or is hidden for more than about a second, usually returns with a new ID.
- If the detector gives a person the wrong role in most frames, the vote keeps the wrong role.
- The touchline and grass checks expect a side-on, wide view. A ball high above the stands is rejected as off the pitch.
- The ball path can still pick a white boot or miss the ball when the detector never sees it.
