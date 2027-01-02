# Deviations & Design Decisions

## Paper-specified

- (To be documented as components are implemented.)

## Our choices / extensions

- **D1 (Seeker LLM):** Seeker is an open-source LLM through Ollama (qwen2.5:3b for local development; a larger open model on Colab/Kaggle for final runs, chosen later). No OpenAI API (no budget). The paper used GPT-4o mini. Status: decided, ours.
- **D2 (Responder VLM):** Hugging Face transformers, LLaVA-1.5-7B in 4-bit on Colab/Kaggle (quantization is ours); a small VLM locally for debugging — status: decided, ours
- **D3 (Confidence, closed sets):** Log-likelihood of each option under the VLM, softmax over candidates so they sum to 1; yes/no uses both options as the two candidates — status: decided, ours
- **D4 (Confidence, open-ended):** Beam search with at least 2 beams, return 2 sequences, softmax over sequence log-probabilities; compare sum vs length-normalized on DEV only — status: decided, ours
- **D5 (No percentage prompting):** Never ask any model to state a percentage for the Responder — status: decided, ours
- **D6 (Relevant issues):** One relevant issue per question — status: decided, ours
- **D7 (Re-answer prompt order):** Caption sentence, hypothesis, confidence word, question — status: decided, ours
- **D8 (Voting fallback & ties):** Empty voting pool keeps VLM's original top-1; ties resolved by higher original VLM confidence — status: decided, ours
- **D9 (Decoding & caching):** VLM greedy (beams only for D4); LLM temperature 0; every call cached; seed 42 — status: decided, ours
- **D10 (Metrics):** Winoground = binary accuracy on yes/no questions plus official text, image, and group scores; VQA-RAD = closed accuracy, open accuracy (normalized exact match), and overall, reported separately — status: decided, ours
- **D11 (LR filter & tau):** Main path has no LR filter and no tau (optional extensions later) — status: decided, ours
- **D12 (Evaluation protocol):** Choose eta on DEV, freeze it, run TEST once; report on full test set and on voting-pool subset — status: decided, ours
- **D13 (Ollama runtime settings):** Ollama runtime settings: temperature 0, seed 42, num_ctx 2048 (to limit memory on an 8 GB laptop), keep_alive 5m. Not in the paper. Status: decided, ours.
- **D14 (Seeker JSON & validation):** Seeker outputs are requested in JSON mode and validated with pydantic, with retries; the paper does not specify an output format. Status: decided, ours.
- **D15 (Answer normalisation):** Answer normalisation = lowercase, punctuation to space, drop a/an/the, collapse spaces; exact match after normalisation. Status: decided, ours.
- **D16 (Winoground metrics):** Winoground metrics = binary accuracy on the yes/no questions (primary, comparable with the paper); `all_four_correct` per example (label-based, defined for any method); official text/image/group scores computed from `P(yes)` when probabilities exist (strict `>`, ties count as failure). The paper only reports the yes/no conversion. Status: decided, ours.
- **D17 (VQA-RAD metrics):** VQA-RAD closed = gold answer is exactly yes or no; open = the rest; closed, open and overall accuracy reported separately. Status: decided, ours.
- **D18 (VQA-RAD image overlap):** VQA-RAD dev is split by image and drawn only from train images that do not appear in test (SHA-256 of decoded image). The v1 random dev had 157 of 268 questions sharing an image with test (kept in `splits/vqa_rad_v1.json`). Changed before any model was run on dev. Test split unchanged. Status: decided, ours.
- **D19 (VLM question prompt):** VLM question prompt = `"USER: <image>\n{question}\nAnswer the question using a single word or phrase. ASSISTANT:"` (LLaVA's short-answer style). The paper only gives a pattern (`"question + short question:"`). Status: decided, ours.
- **D20 (Caption prompt):** Caption prompt = `"Describe this image in one short sentence."`, greedy, 40 new tokens. The paper uses a `"a photo of"` style prompt. Status: decided, ours.
- **D21 (Confidence):** Closed questions: sum of option token log-probs after the prompt, softmax over the options (D3 implemented). Open questions: beam search (6 beams, 4 returned, 8 new tokens) gives candidate texts, deduplicated by normalised text; each candidate is rescored by teacher-forced log-likelihood; top 2 kept; softmax over those 2 (D4 implemented). Scoring has no end-of-sequence term, which favours short answers; `rank_mode` `sum` is the default and the per-token mean version is stored (`conf_mean`) for a dev-only comparison. Status: decided, ours.
- **D22 (Baseline answer):** The baseline answer of every question is the top-1 candidate of this procedure, so the baseline, eta and SIRI use the same confidences. Status: decided, ours.
- **D23 (Baseline runner):** Baseline = top-1 candidate of the D21 confidence procedure (same as D22), run on dev only through `scripts/run_baseline.py`, resumable, one jsonl row per question. Status: decided, ours.
- **D24 (Bootstrap CIs):** Confidence intervals use a cluster bootstrap (1000 resamples, seed 42) over images (VQA-RAD) or examples (Winoground), because questions about the same image are not independent. VQA-RAD dev has only 40 unique images, so intervals will be wide. Status: decided, ours.
- **D25 (Confidence bins):** Accuracy by top-1 confidence bin is computed on dev only and is used only to choose the eta grid (Phase 5); the test split is never used for it. Status: decided, ours.
- **D26 (Drive storage & test guard):** Results and the model-output cache are stored on Google Drive (`siri_results/`) so a Colab disconnect loses no work. The test split is locked by `common/guard.py`: it needs `--allow_test` and `configs/frozen.yaml`, which does not exist until Phase 5. Status: decided, ours.
- **D27 (Smoke-test observation):** (observation, not a decision) In a 10-example smoke test on dev, every closed-question top-1 confidence was between 0.50 and 0.71. The full dev baseline will show whether accuracy varies with confidence. Any change to the VLM prompt wording will be compared on dev only. Status: decided, ours.
- **D28 (rank_mode):** `rank_mode` stays `"sum"` (the mean version differs by one question on VQA-RAD open dev). Status: decided, ours.
- **D29 (VLM prompt):** The VLM prompt (D19) is not tuned. D27 allowed a prompt comparison on dev only if accuracy were flat across confidence bins; Winoground bins are not flat and VQA-RAD dev has only 40 images. Status: decided, ours.
- **D30 (VQA-RAD dev observation):** (observation) VQA-RAD closed dev accuracy equals the majority-class rate, and the VQA-RAD open top-2 ceiling under exact match is 0.148. Status: decided, ours.
- **D31 (Open-ended exact match):** Open-ended answers keep the exact-match metric of D15 (normalised text). Its strictness was observed on dev (`'X ray'` vs `'xray'`, `'on the left'` vs `'left'`, `'one'` vs `'1'`). The metric is not changed after seeing dev outputs; a lenient variant may be added later as a clearly labelled secondary metric. Status: decided, ours.
- **D32 (Main SIRI comparisons):** Main SIRI comparisons use Winoground and VQA-RAD closed questions. VQA-RAD open is reported separately (baseline top-1 0.074, top-2 ceiling 0.148) and is run through SIRI only if time allows. The paper text we read does not state how open-ended VQA-RAD questions were handled. Status: decided, ours.
- **D33 (Yes-bias observation & plan):** (observation and plan) The VLM is biased toward `"yes"` (Winoground 0.75, VQA-RAD closed 0.618 predicted-yes). Phase 5 must include a calibrated-threshold control (threshold on `P(yes)` chosen on dev, then frozen) so that any SIRI gain can be separated from simple de-biasing. The Winoground text/image/group scores compare `P(yes)` within pairs, so they are not affected by the bias. Status: decided, ours.
- **Caption:** Exact prompt per VLM — status: undecided
- **Question prompt:** Exact template per VLM — status: undecided
- **Relevant issue:** Prompt text and examples — status: undecided
- **Hypotheses:** Prompt text and output format — status: undecided
- **Hypothesis confidence:** Prompt text, one call vs one per hypothesis — status: undecided
- **Re-answer prompt:** Exact wording of the confidence word — status: undecided
- **eta:** Grid values — status: undecided
