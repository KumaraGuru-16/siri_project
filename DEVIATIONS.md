# Deviations & Design Decisions

## Paper-specified

- (To be documented as components are implemented.)

## Our choices / extensions

- **D1 (Seeker LLM):** Pluggable backend; default for development is a local model via Ollama (chosen after checking RAM and `ollama list`), optional final comparison with a hosted API model (paper used GPT-4o mini) — status: decided, ours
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
- **Caption:** Exact prompt per VLM — status: undecided
- **Question prompt:** Exact template per VLM — status: undecided
- **Relevant issue:** Prompt text and examples — status: undecided
- **Hypotheses:** Prompt text and output format — status: undecided
- **Hypothesis confidence:** Prompt text, one call vs one per hypothesis — status: undecided
- **Re-answer prompt:** Exact wording of the confidence word — status: undecided
- **eta:** Grid values — status: undecided
