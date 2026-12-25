# Pitch mapping

Turns picture positions into metres on a 105 x 68 m pitch. Run `track.py` on the clip first, then:

1. `.venv\Scripts\python pipeline\scripts\mark_pitch.py clips\my_clip.mp4 --seconds 0`, or the task
   **6. Mark the pitch on a clip**. Click the points it asks for and skip those you cannot see. Four is the minimum,
   eight or more is better, spread over the picture and not all on one line. Points are saved in `configs/pitch/`.
2. `.venv\Scripts\python pipeline\scripts\map_pitch.py clips\my_clip.mp4`, or the task **7. Map a clip to the pitch**.

This writes to `runs/pitch/`:
- `<clip>.mp4`: the clip with the pitch model drawn on it in red, above the top-down view
- `<clip>_pitch.mp4`: the top-down view alone, with no broadcast footage in it
- `<clip>.json`: people and ball in metres for every frame, with the homography used

`x` runs left to right along the touchline and `y` from the far touchline (0) to the near one, as the camera sees it.

## How it works
1. **Homography:** the pitch is flat, so one 3x3 matrix links metres to pixels. The marked points fix it for one frame.
2. **Lens bend:** real lenses curve straight lines slightly. One number per clip corrects that, chosen as the value that
   makes the pitch model fit the painted lines best.
3. **Following the camera:** optical flow on the background, with people masked out, gives the movement from each frame
   to the next. RANSAC throws out points that move differently, such as animated adverts.
4. **Correction on the lines:** following alone drifts. In every frame, each point of the pitch model looks sideways for
   the nearest painted line, and weighted least squares moves the model on to them. Stray matches count for little.
5. **Position:** a person stands where the bottom middle of their box touches the ground.

Marks work forwards and backwards in time. After a camera cut there is no mapping until a marked frame in the new shot,
so mark one frame per shot.

## Accuracy on psg_bayern_2
Marked on the first frame only, 14 points. All 624 frames were mapped, while the camera panned from one end to the other.

| Check | Result |
|---|---|
| Distance from the painted lines | 0.39 px, median |
| 19 points read by eye from frames 400 and 600, not used for mapping | 0.15 m and 0.22 m median, 0.41 m worst |
| The same points without the correction on the lines | 0.34 m and 0.67 m median, 2.07 m worst |
| Mapping from frame 0 against mapping backwards from frame 600 | 0.002 m median, 0.18 m worst |

The table comes from the first-frame marks alone. The clip has since been marked at 24 s too, on the left side.

These measure the pitch, not the players: errors in the boxes around people come on top. Three more clips, from three stadiums in all, were checked by eye only: every frame was mapped and at least 83% of the line in view was found.

## Known limits
- The pitch is assumed to be 105 x 68 m. Real ones vary, which shifts distances slightly.
- A ball in the air is placed too far from the camera, because only the ground can be mapped.
- Jumping players, and players whose feet are hidden, are placed wrongly for a moment.
- Positions are not smoothed yet, so they shake a little from frame to frame.
- Frames with few lines in view fall back on camera following alone. `line_support` in the JSON shows how much
  painted line was found.
