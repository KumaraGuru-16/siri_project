# SIRI paper specification (our reading; verify against the paper)

| Component | Paper specifies | Reference | Left open |
|---|---|---|---|
| Responder candidates | Frozen VLM returns top-K answer candidates for the question; K=2 chosen empirically; candidate confidences sum to 1 | Eq 2, Eq 8, Sec III-B | How confidence is computed; how candidates are made for open-ended questions. DECISION NEEDED |
| Caption | Same VLM, caption prompt, one output | Eq 2 | Exact prompt per VLM, decoding. DECISION NEEDED |
| Question prompt | Example: question + "short question:" (LLaVA style) | Sec III-B | Exact template per VLM. DECISION NEEDED |
| Relevant issue | LLM gets question, candidates, caption; returns issues that help tell candidates apart | Eq 3, Fig 6a | Prompt text and examples; number of issues per question. DECISION NEEDED |
| Issue answers | Responder answers each issue with top-K candidates plus confidence | Alg 1 line 4 | Same confidence method as above |
| Hypotheses | LLM writes one fluent hypothesis per (question candidate, issue candidate) pair; 4 when K=2 | Eq 4, Fig 4, Fig 6b | Prompt text and output format. DECISION NEEDED |
| Hypothesis confidence | LLM scores each hypothesis in [0,1], given the caption | Eq 5, Fig 6c | Prompt text, temperature, one call vs one per hypothesis. DECISION NEEDED |
| Confidence words | Impossible <0.2, Unlikely 0.2-0.4, Possible 0.4-0.7, Likely 0.7-0.9, Probable >=0.9; stated as unoptimized | Sec IV-A | Boundary handling (we use lower-inclusive) |
| MVKB | Entries of (hypothesis, confidence word, issue-answer confidence) | Alg 1 | Storage format |
| Re-answer prompt | Caption sentence 'This is a scene of "caption". In the above scene:' + hypothesis; Alg 2 concatenates hypothesis, word, image, question | Sec IV-A, Alg 2 line 9 | Exact order and wording of the confidence word. DECISION NEEDED |
| Voting | Responder re-answers (top-1); if the answer is in the candidate set, add the issue-answer confidence to its pool; highest sum wins | Alg 2, Fig 3 | Empty-pool fallback, ties. DECISION NEEDED |
| eta | If the VLM top-1 confidence is above eta, keep its answer (as in Q-D) | Sec IV-B | Grid; which data selects eta. DECISION NEEDED |
| tau | Discard a relevant issue if its top-1 confidence is below tau; analysis only (Table V), not main Table III | Sec IV-C | Grid |
| LR filter | Optional; features f1 (hypothesis confidence), f2 (intra-group difference, Eq 6), f3 (issue top-1 confidence); label = hypothesis led to the correct vote; low scores get weight 0; not used in the fair comparison | Sec III-D | Threshold gamma; initialization data. DECISION NEEDED |
| Winoground | Converted to yes/no: does "caption" describe the image (following Q-D) | Sec IV-A | Metric, splits. DECISION NEEDED |
| Datasets | ScienceQA, A-OKVQA, VQA-RAD, Winoground | Sec IV-A | Splits, filtering, format, metrics. DECISION NEEDED |
| Models | VLMs: BLIP-2 FlanT5-XL 3B and XXL 11B, LLaVA-1.5 7B and 13B. LLMs: GPT-4o mini, GPT-3.5-turbo; also open Qwen and Gemma 1.5B-32B | Sec IV-A, Fig 9 | Model snapshots, quantization |
| Decoding | Not specified | none | DECISION NEEDED |
| Metrics | Accuracy implied; not defined per dataset | none | DECISION NEEDED |
| Reported samples | Table III uses samples with at least one answer in the voting pool | Sec IV-B | See inconsistency 6 |
| Cost | Tokens and time compared with Q-D; K=2..4 | Tables VIII, IX | none |

## Possible inconsistencies in the paper (our reading; verify)
1. Alg 2 assigns Q* on line 10 but tests "y" on line 11; y is undefined, probably Q*.
2. The symbol P_C is used for the caption prompt (Eq 2) and the confidence prompt (Eq 5, Fig 6c).
3. The tau analysis paragraph speaks of an "optimized eta" although it is about tau. Ambiguous.
4. The LR model is called linear regression (Sec III-D) but later logistic regression with L2, C=1.0, L-BFGS (Sec IV-C).
5. Fig 3 shows one relevant issue (4 hypotheses); Fig 8(d) shows two (8 hypotheses). The rule for the number is not stated.
6. Table III is computed on samples with at least one answer in the voting pool, not clearly on all samples.
7. The data used to choose eta is not stated ("optimized thresholds with the same grid").
8. Cross-reference slips: "Fig. VI" (probably Table VI), "Tables I and V settings" (probably III and V).
9. Eq 9 treats the hypothesis scores as a normalized likelihood, but the LLM scores each hypothesis independently and Alg 2 does not compute Eq 10; the Bayesian view is motivation, checked only indirectly.
10. The LR model is initialized with data from the same dataset and another VLM, which risks leakage unless kept apart from test data.
