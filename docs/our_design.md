# Our design decisions (our style; each is logged in DEVIATIONS.md)
D1 Seeker LLM: pluggable backend. Default for development: a local model via
   Ollama (model chosen after checking RAM and `ollama list`). Optional
   final comparison: a hosted API model. The paper used GPT-4o mini.
D2 Responder VLM: Hugging Face transformers, LLaVA-1.5-7B in 4-bit on
   Colab/Kaggle (quantization is ours); a small VLM locally for debugging.
D3 Confidence for closed sets (yes/no, multiple choice): log-likelihood of
   each option under the VLM, softmax over the candidates, so they sum to 1.
   Yes/no: both options are the two candidates.
D4 Confidence for open-ended questions (VQA-RAD open): beam search with at
   least 2 beams, return 2 sequences, softmax over their sequence
   log-probabilities. Compare sum vs length-normalized on DEV only.
D5 Never ask any model to state a percentage for the Responder.
D6 One relevant issue per question.
D7 Re-answer prompt order: caption sentence, hypothesis, confidence word,
   question.
D8 Empty voting pool: keep the VLM's original top-1. Ties: higher original
   VLM confidence wins.
D9 Decoding: VLM greedy (beams only for D4); LLM temperature 0; every call
   cached; seed 42.
D10 Metrics: Winoground = binary accuracy on the yes/no questions plus the
   official text, image and group scores. VQA-RAD = closed accuracy, open
   accuracy (normalized exact match), and overall, reported separately.
D11 Main path has no LR filter and no tau (optional extensions later).
D12 Protocol: choose eta on DEV, freeze it, run TEST once. Report on the
   full test set and also on the voting-pool subset.
