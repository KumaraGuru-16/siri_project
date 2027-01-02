# Phase 3 dev baseline (LLaVA-1.5-7B, 4-bit; DEV split only)
Date: 2027-01-02
Numbers were printed by scripts/analyze_baseline.py and a Colab summary
cell. The test split was not used.

## Winoground dev (120 examples, 480 yes/no questions)
- binary accuracy 0.558 (95% CI by example 0.5333 to 0.5833); a constant
  answer scores 0.5
- all four questions correct: 0.033
- text 0.417, image 0.375, group 0.258 (chance: 0.25, 0.25, 0.167)
- accuracy by top-1 confidence bin (n, acc): 0.5-0.6 (192, 0.453);
  0.6-0.7 (160, 0.575); 0.7-0.8 (90, 0.656); 0.8-0.9 (30, 0.800);
  0.9-0.99 (8, 0.750)
- mean top-1 confidence: correct 0.659 (n=268), wrong 0.618 (n=212)

## VQA-RAD dev (274 questions from 40 images)
- closed accuracy 0.553 (n=152; 95% CI by image 0.4485 to 0.6583)
- open accuracy 0.074 (n=122), sum ranking; 0.082 with per-token mean
  ranking; overall 0.339 (sum ranking)
- closed gold labels: no 84, yes 68. Always yes = 0.447; always no = 0.553
  (derived). The model's closed accuracy equals the majority-class rate.
- top-2 accuracy: closed 1.000 (trivial: the two candidates are yes and
  no); open 0.148 for both rankings
- closed accuracy by bin (n, acc): 0.5-0.6 (65, 0.446); 0.6-0.7 (43,
  0.698); 0.7-0.8 (30, 0.500); 0.8-0.9 (13, 0.769); 0.9-0.99 (1, 0.0)
- mean top-1 confidence, closed: correct 0.658 (n=84), wrong 0.634 (n=68)
- mean top-1 confidence, open: correct 0.708 (n=9), wrong 0.652 (n=113)
- open-ended accuracy by bin is in the summary JSON on Drive

## Speed
Winoground 706 s for 480 questions (1.47 s each). VQA-RAD 961 s for 274
(closed 1.42 s, open 6.11 s). The mean-ranking run took 195 s but reused
cached closed-question results, so its timings are not comparable.

## Diagnostics (dev only)
Closed-question (gold, prediction) counts:
- Winoground: (yes,no) 46; (no,no) 74; (no,yes) 166; (yes,yes) 194.
  Predicted-yes share 0.75; gold yes 0.50. Recall on yes 0.808, on no
  0.308.
- VQA-RAD closed: (no,yes) 47; (yes,yes) 47; (no,no) 37; (yes,no) 21.
  Predicted-yes share 0.618; gold yes 0.447. Recall on yes 0.691, on no
  0.440; balanced accuracy about 0.565 (derived).
- So the model is biased toward "yes"; it is not following the majority
  label. Correction to the earlier remark: the equality between closed
  accuracy (0.553) and the always-no rate (0.553) is a coincidence of
  two opposing effects.

VQA-RAD open, first 25 dev rows (inspected on dev): top-1 mismatches
caused by spelling or phrasing include 'X ray' vs gold 'xray'
('Xray' was candidate 2), 'Left' vs gold 'on the left', '0'/'1' vs gold
'one'. Two near-identical spellings can occupy both candidate slots.
Top-1 is 0.074 and top-2 is 0.148 (18 of 122 is the top-2 count implied
by 0.148; derived).
