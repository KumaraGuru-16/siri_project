# Responder confidence: options and our choice
Paper: confidences exist and sum to 1 (Eq 8); the method to compute them is
NOT specified.
(a) Closed sets: score each option by the VLM's log-likelihood of the option
    text after the prompt; softmax over the options. CHOSEN (D3).
(b) Open-ended: (1) beam search returning 2 sequences, softmax of sequence
    log-probs; (2) score a fixed answer vocabulary; (3) sample and count.
    CHOSEN: (1) (D4); (2) and (3) not used.
Not allowed: asking the model to say a probability.
Reference to check later: the Q-D paper (SIRI follows it for eta).
