# Brand

Speculum is Latin for mirror. One wedge is the label, the other is what the regulation recomputes. A label complies when the two match. In the mark, one tip does not.

## Palette

| Role | Light ground `#ffffff` | Dark ground `#0d1117` |
|---|---|---|
| Loud: the mark, the axis, the flagged field's name | `#111111` | `#fffff5` |
| Mid: every wedge in the hero | `#b9b8ab` | `#4d5662` |
| Muted: the names of fields that match | `#666660` | `#9a9a90` |
| Green (the slipped tip only) | `#0c7d5c` (5.12:1) | `#3fcf9a` (9.56:1) |

Flat fills only, no background. Green marks a mismatch and nothing else.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Drawn on a 64 grid, cropped to `viewBox="4 3 56 58"`. Three paths:

- the left wedge: a right triangle 24 wide and 56 tall, (29, 4), (29, 60), (5, 60), in ink;
- the right wedge: its mirror image on x = 32, cut level at y = 25. The part below the cut stays in place from y = 28.5, in ink;
- the tip above the cut, moved 6 away from the axis, in green.

The axis is the gap between the wedges, 6 wide. It is not drawn. The mark carries no letters. In one colour, fill all three paths with ink.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`. An 880 x 320 box. The two files share every path and differ only in tone; the axis is 3 thick in light and 2.7 in dark. The axis is drawn: one line across the middle, from x = 83 to x = 797, so the drawing keeps the same margin on both sides. Three wedges of the mark's proportion (3 wide to 7 tall), 104, 124 and 114 high, stand on it. A wedge's height stands for the value printed on the label; its mirror image below the line, in the same tone, is the value the rule recomputes. A pair that agrees is an exact mirror. The third wedge above the line carries the mark's fault: the same cut, the same gap, the tip moved sideways, in green. Its reflection stays whole.

Three labels in outlined Satoshi Medium, size 28, on one baseline just above the axis, each 14 to the right of its wedge: "serving size", "calories", "sodium". They are lines the generator prints on its Nutrition Facts panel (`Serving Size`, `Calories`, `Sodium (mg)` in `forge/src/specula_forge/generate.py`) and the oracle checks. The pairs are spaced so 52 separates each name from the next wedge.

The heights are not data.

## Build

No build step. Mark and hero are static files; edit the paths to change them. There is no results figure, because the repo commits no machine-readable result file.
