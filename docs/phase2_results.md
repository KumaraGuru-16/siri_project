# Phase 2 results
Date: 2026-12-31

## Laptop tests
python -m pytest tests -q -> 8 passed in 41.64s

## Ollama smoke tests (laptop, cache + JSON mode)
qwen2.5:3b: call 1 text='Blue' cached=False seconds=19.24; call 2
cached=True seconds=0.00; json call seconds=0.46 raw='{"score": 0.7}';
JSON parse OK.
llama3.2:3b: call 1 text='Blue.' cached=False seconds=17.83; call 2
cached=True seconds=0.00; json call seconds=1.88 raw='{"score": 0.2}';
JSON parse OK.
Note: the first call includes model loading time. The two models gave
different scores (0.7 vs 0.2) for the same sentence; this is one example,
not a conclusion.

## Colab (Tesla T4)
- Repo cloned from GitHub (60 objects); requirements-colab installed.
- VQA-RAD: train 1,793 rows, test 451 rows. Winoground: test 400 rows.
- Winoground yes/no: dev 480 questions (120 examples), test 1,120
  questions (280 examples).
- LLaVA-1.5-7B (4-bit) download: 14.1 GB in about 5m30s; cell took about
  7 minutes in total. The download repeats in every new Colab session.
- Smoke example: VQA-RAD train index 0, question "are regions of the brain
  infarcted?", gold "yes".
- Greedy answer: 'Yes, the image shows a brain scan with infarcted
  regions. These inf'
- Top-5 next-token probabilities: 'Yes' 0.6503, 'The' 0.1406,
  'Based' 0.0730, 'In' 0.0526, 'It' 0.0151.
- Peak VRAM: 4.86 GB.

## Finding
Raw first-token probability is not a yes/no confidence: about 35% of the
probability mass is on sentence-starting words. Confidence must be
computed by scoring the candidate options and normalising over them
(decision D3).

## check_ollama.py (laptop)
```
RAM: 0.4 GB free of 8.4 GB
WARNING: under 2 GB free. Close other programs before running the 3B model.
Installed Ollama models: ['qwen2.5:3b', 'nomic-embed-text:latest', 'llama3.2:3b']
Configured Seeker model 'qwen2.5:3b' installed: True
OK: Ollama is reachable and the model is installed.
```
