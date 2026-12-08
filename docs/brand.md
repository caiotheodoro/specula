# Brand

Speculum is Latin for mirror. One wedge is the label, the other is what the regulation recomputes. A label complies when the two match. In the mark, one tip does not.

## Palette

| Role | Light ground `#ffffff` | Dark ground `#0d1117` |
|---|---|---|
| Ink | `#111111` | `#fffff5` |
| Muted (reflections in the hero) | `#666660` | `#9a9a90` |
| Green (the slipped tip only) | `#0c7d5c` (5.12:1) | `#3fcf9a` (9.56:1) |

Flat fills only. Green marks a mismatch and nothing else.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Drawn on a 64 grid, cropped to `viewBox="4 3 56 58"`. Three paths:

- the left wedge: a right triangle 24 wide and 56 tall, (29, 4), (29, 60), (5, 60), in ink;
- the right wedge: its mirror image on x = 32, cut level at y = 25. The part below the cut stays in place from y = 28.5, in ink;
- the tip above the cut, moved 6 away from the axis, in green.

The axis is the gap between the wedges, 6 wide. It is not drawn. The mark carries no letters. In one colour, fill all three paths with ink.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`. A 900 x 300 box. Here the axis is drawn: one bar 4 high across the middle. Thirteen wedges of the mark's proportion (3 wide to 7 tall), 44 to 120 high, stand above it in ink. Each has its mirror image below it in muted. In three of the thirteen the reflection carries the mark's fault: the same cut, the same gap, the tip moved sideways, in green.

The count is not data. Thirteen and three were chosen for rhythm.

## Build

No build step. Mark and hero are static files; edit the paths to change them. There is no results figure, because the repo commits no machine-readable result file.
