# Tracking and teams

`.venv\Scripts\python pipeline\scripts\track.py clips\my_clip.mp4`, or the task **5. Track my clips** for every clip.
It uses the first-round `players` and `ball` models and writes two files per clip to `runs/track/`:
- `<clip>.mp4`: each person with an ID. Players are drawn in their shirt colour with team A or B, or in
  purple with `?` when their shirt matches neither team. The ball is yellow when detected, white when estimated.
- `<clip>.json`: the same data per frame, plus the two shirt colours and the camera movement, for the later stages.

Rerunning a clip replaces both files. Settings are under `tracking` in `configs/detector.yaml`.

## How it works
**First pass, frame by frame**
1. Detect people at a low threshold (0.1), so half-hidden people are not lost.
2. Measure how the camera moved, using sparse optical flow.
3. Predict where each known person should be now (Kalman filter), corrected for the camera.
4. Match predictions to detections by box overlap (IoU): confident detections first, then weak ones. New IDs need 0.4.
5. Find the grass and the near touchline, drop ball candidates outside them, and note whose feet are outside.
6. In every fifth frame, measure the shirt colour of each person nobody overlaps.
7. Start again with new IDs when the colour histogram jumps, which means a camera cut.

**Second pass, over the whole clip**
1. Each track gets its most common role, weighted by confidence.
2. Tracks under 0.4 s are dropped, and so are "players" who are mostly off the pitch.
3. Dynamic programming picks the most believable ball path: limited speed, and a ball that never moves counts for less.
4. Gaps of up to 0.5 s in the ball path are filled by linear interpolation and marked `estimated`.
5. Players are split into two teams by shirt colour.

## How teams are found
1. **Shirt from background:** KMeans splits the torso into two colours. The one further from the grass beside the player
   is shirt, and both are kept on striped shirts.
2. **One colour per player:** the median over all sampled frames, in CIELAB, where distance roughly matches how
   different two colours look.
3. **Two teams:** KMeans with two groups, started from the pair of players that best explains everyone else.
4. **Neither team:** a player further than `max_distance` from both teams gets none. That is usually a goalkeeper the
   detector called a player, or a member of staff.

Team A is always the darker shirt. Goalkeepers are not given a team yet, because their kit does not show it.

## Known limits
- Two teams in similar colours, or strong sun and shade on one pitch, have not been tested.
- Staff in a team's colours who stand on the pitch can be given that team.
- No ID accuracy has been measured (HOTA, IDF1). It has only been checked by eye.
- Someone who leaves the picture, or is hidden for more than about a second, usually returns with a new ID.
- If the detector gives a person the wrong role in most frames, the vote keeps the wrong role.
- The touchline and grass checks expect a side-on, wide view. A ball high above the stands is rejected as off the pitch.
- The ball path can still pick a white boot or miss the ball when the detector never sees it.
