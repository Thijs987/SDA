import os
import sys
import json
import random

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import NGramModel  # noqa: E402
from preprocess import load_tokens  # noqa: E402

DATA_FILE = "data/text_only.txt"
N_VALUES = [1, 2, 3, 4, 5]
N_FOLDS = 10
TEXT_LENGTH = 10000
N_BOOT = 10000
SEED = 42


def make_folds(tokens, n_folds):
    size = len(tokens) // n_folds
    folds = []
    for i in range(n_folds):
        test = tokens[i * size:(i + 1) * size]
        train = tokens[:i * size] + tokens[(i + 1) * size:]
        folds.append((train, test))
    return folds


def all_ngrams(tokens, n):
    """Return all overlapping N-grams."""

    n_grams = []

    for i in range(len(tokens) - n + 1):
        n_grams.append(tuple(tokens[i:i+n]))

    return n_grams


def ngram_frequencies(tokens, n):
    """Count the occurrences of each N-gram."""

    freqs = {}
    n_grams = all_ngrams(tokens, n)

    for n_gram in n_grams:
        if n_gram not in freqs:
            freqs[n_gram] = 1
        else:
            freqs[n_gram] += 1

    return freqs


def originality(generated, training):
    """Calculate originality of the generated text compared to the training data."""
    keys_generated = list(generated.keys())
    keys_training = list(training.keys())
    original_keys = 0
    for key in keys_generated:
        if key not in keys_training:
            original_keys += 1

    return original_keys / len(keys_training)


def bootstrap_ci(values, rng):
    values = np.asarray(values)
    samples = rng.choice(values, size=(N_BOOT, len(values)), replace=True)
    means = samples.mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def generate_fixed_length(model, contexts, length, max_attempts=100):
    """Generate a text containing exactly the requested number of tokens."""

    for attempt in range(max_attempts):

        # Select a random starting context
        seed = random.choice(contexts)

        # The model includes the seed in its output
        generated = model.generate(seed, length - len(seed))

        if len(generated) == length:
            return generated

    raise RuntimeError(
        f"Could not generate {length} tokens with N={model.n}"
    )


def run_experiment(folds):
    # every N is scored on the same test positions, so the comparison is fair
    results = {n: [] for n in N_VALUES}

    for train, _ in folds:
        for n in N_VALUES:
            model = NGramModel(n)
            model.train(train)
            generated = generate_fixed_length(model, list(model.transitions.keys()), TEXT_LENGTH)
            results[n].append(originality(ngram_frequencies(generated, n), ngram_frequencies(train, n)))

    return results


def summarize(results, rng):
    print(f"\n{'N':>3} {'Mean originality':>20} {'95% CI':>22}")
    summary = {}
    for n in N_VALUES:
        mean = float(np.mean(results[n]))
        lo, hi = bootstrap_ci(results[n], rng)
        summary[n] = {"mean": mean, "ci": [float(lo), float(hi)],
                      "folds": results[n]}
        ci = f"[{lo:.3f}, {hi:.3f}]"
        print(f"{n:>3} {mean * 100:>19.2f}% {ci:>22}")
    return summary


def save_results(summary):
    os.makedirs("results", exist_ok=True)
    with open("results/sq3_originality.json", "w") as f:
        json.dump(
            {
                "folds": N_FOLDS,
                "text_length": TEXT_LENGTH,
                "summary": summary
            },
            f, indent=2)


def plot_results(summary):
    means = [summary[n]["mean"] * 100 for n in N_VALUES]
    err = [[(summary[n]["mean"] - summary[n]["ci"][0]) * 100 for n in N_VALUES],
           [(summary[n]["ci"][1] - summary[n]["mean"]) * 100 for n in N_VALUES]]

    os.makedirs("graphs", exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.errorbar(N_VALUES, means, yerr=err, fmt="o-", capsize=4)
    plt.xticks(N_VALUES)
    plt.xlabel("N-gram size (N)")
    plt.ylabel("Originality (original ngrams/ generated ngrams)")
    plt.title("SQ3: originality of generated text (higher is better)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graphs/sq3_originality.png", dpi=150)


def main():
    rng = np.random.default_rng(SEED)
    tokens = load_tokens(DATA_FILE)
    folds = make_folds(tokens, N_FOLDS)
    fold_size = len(tokens) // N_FOLDS
    print(f"{len(tokens)} tokens, {N_FOLDS} folds of ~{fold_size} tokens")

    results = run_experiment(folds)
    print(results)
    summary = summarize(results, rng)
    save_results(summary)
    plot_results(summary)

    print("\nSaved graphs/sq3_originality.png and "
          "results/sq3_originality.json")


if __name__ == "__main__":
    main()
