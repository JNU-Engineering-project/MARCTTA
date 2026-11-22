# Seed 1 ablation excerpt

| Configuration | C Macro Dice | D Macro Dice | C/D equal-domain Macro Dice |
|---|---:|---:|---:|
| A/B-only Memory Pro + original Source Anchor; LVC HGB off | 0.8338 | 0.8296 | 0.8317 |
| Both upgraded Pros off; original source/memory logic | 0.8333 | 0.8279 | 0.8306 |

Difference: `+0.0011` Macro Dice (`+0.11` percentage points), one Seed only. The source report records 83.17%, not 83.07%.

The C/D flow order preserves the former CDG stream's C/D subsequence. That original stream ordering used source-model quality scores for difficulty balancing, so this is not a label-blind test order.
