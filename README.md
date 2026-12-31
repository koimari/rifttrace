# RiftTrace

**Turn a League of Legends recording into ten time-stamped champion paths.**

RiftTrace reads the minimap in a spectator VOD. For each champion, it records a position, a confidence score, and how the position was obtained. The video stays on your machine.

[Reading a trace](#reading-a-trace)  ·  [Accuracy](#accuracy)  ·  [Research](#research)

## Reading a trace

Imagine reviewing the ten seconds before a dragon fight. When did the support leave lane? Where did the jungler cross the river? Which parts of their paths were hidden by overlapping icons?

Each row represents one champion at one moment. This illustrative excerpt shows a brief overlap followed by a broadcast cut.

| Video time | Champion | X | Z | Source |
| --- | --- | ---: | ---: | --- |
| 12:04.000 | Leona | 8,420 | 5,610 | Detected |
| 12:04.100 | Leona | 8,392 | 5,644 | Interpolated |
| 12:04.200 | Leona | 8,364 | 5,678 | Detected |
| 12:04.300 | Leona | — | — | Unavailable |

**Detected** positions come from the tracker. Optional gap recovery can interpolate between observations or briefly hold a nearby position. **Missing** means the tracker has no position for that champion. **Unavailable** means the frame itself could not be used.

For a conservative review, use detected rows only. For a path visualization, draw estimates with a dashed line and leave unavailable intervals blank.

## Accuracy

A sample counts as correct when the **right champion** is within **450 game units** of its reference position. Missing positions count as failures. Reporting accuracy only when a prediction exists would hide the hardest moments.

| Synthetic checkpoint | Game A | Game B |
| --- | ---: | ---: |
| Direct tracking | 82.4% | 80.0% |
| With experimental gap recovery | 91.7% | 90.8% |
| With recovery, including unavailable time | 89.6% | 87.1% |

These are development results from two previously studied games. The first two rows cover live minimap samples. The last row counts every reference sample for living champions, including broadcast cuts. Recovery improves coverage but also increases mistaken identities in crowds. These games cannot establish accuracy on a new recording.

## Research

The current work focuses on separating reliable detections from uncertain estimates when champions overlap. A second question is how far ahead a player's route, destination and arrival time can be predicted from the game so far. Forecasting requires a separate evaluation that hides every future frame.

RiftTrace is an independent project. League of Legends is a trademark of Riot Games.
