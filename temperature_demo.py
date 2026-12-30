import random

# Toy "model output": probabilities for the next token
# after the prompt "The capital of France is"
next_token_probs = {
    " Paris": 0.92,
    " the": 0.03,
    " a": 0.02,
    " located": 0.02,
    " beautiful": 0.01,
}

def apply_temperature(probs, temperature):
    """Low temperature sharpens the distribution, high temperature flattens it."""
    scaled = {tok: p ** (1 / temperature) for tok, p in probs.items()}
    total = sum(scaled.values())
    return {tok: s / total for tok, s in scaled.items()}

def sample(probs):
    """Pick one token at random, weighted by its probability."""
    tokens = list(probs.keys())
    weights = list(probs.values())
    return random.choices(tokens, weights=weights)[0]

for temperature in [0.2, 1.0, 2.0]:
    adjusted = apply_temperature(next_token_probs, temperature)
    picks = [sample(adjusted) for _ in range(10)]
    print(f"Temperature {temperature}: {picks}")
