# Dataset Documentation

**Download date:** 2026-12-26

## 1. VQA-RAD

- **Source:** `flaviagiammarino/vqa-rad` (Hugging Face Hub)
- **Official splits & sizes:**
  - `train`: 1,793 examples
  - `test`: 451 examples
- **Field names:** `image` (`Image`), `question` (`string`), `answer` (`string`)
- **Project splits (`splits/vqa_rad.json`, `seed=42`):**
  - `dev` (`dev_from: "train"`): 268 examples (closed: 153, open: 115)
  - `train_rest` (`train` remainder): 1,525 examples
  - `test` (`test_from: "test"`, official test split): 451 examples (closed: 251, open: 200)
  - *Closed question definition:* `answer.strip().lower() in ("yes", "no")`
- **License:** `cc0-1.0` (verified in Hugging Face Hub dataset card metadata `card_data` for `flaviagiammarino/vqa-rad`).

### VQA-RAD image overlap (dev vs test)

Measured via `scripts/check_image_overlap.py` (SHA-256 of RGB image bytes; splits not modified per D18):
- `dev_questions`: 268 (`dev_unique_images`: 177)
- `test_questions`: 451 (`test_unique_images`: 203)
- `dev_questions_whose_image_is_also_in_test`: 157
- `dev_image_question_pairs_also_in_test`: 0

## 2. Winoground

- **Source:** `facebook/winoground` (Hugging Face Hub)
- **Official splits & sizes:**
  - `test`: 400 examples
- **Field names:** `id` (`int32`), `image_0` (`Image`), `image_1` (`Image`), `caption_0` (`string`), `caption_1` (`string`), `tag` (`string`), `secondary_tag` (`string`), `num_main_preds` (`int32`), `collapsed_tag` (`string`)
- **Project splits (`splits/winoground.json`, `seed=42`, split by example):**
  - `dev`: 120 examples -> 480 yes/no questions (`data/winoground_yesno_dev.json`)
  - `test`: 280 examples -> 1,120 yes/no questions (`data/winoground_yesno_test.json`)
  - *Yes/No conversion:* 4 questions per example using `"Does '<caption>' describe the image?"` for `(image_0, caption_0) -> yes`, `(image_0, caption_1) -> no`, `(image_1, caption_1) -> yes`, `(image_1, caption_0) -> no`.
- **License:** `TO VERIFY` (no standard `license` field in Hugging Face Hub `card_data` for `facebook/winoground`; `extra_gated_prompt` states: *"By clicking on 'Access repository' below, you also agree that you are using it solely for research purposes. The full license agreement is available in the dataset files."*).
