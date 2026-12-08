# Evan Yazji - 14382202
# SDA project, Team 1 - Subquestion 4
# Does increasing the N-gram size improve the model's ability to predict
# unseen text?
#
# Run from the repo root:  python Experiments/sq4_cross_entropy.py

import os
import sys
import math
import json

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import NGramModel  # noqa: E402
from preprocess import load_tokens  # noqa: E402

DATA_FILE = "data/text_only.txt"
N_VALUES = [1, 2, 3, 4, 5]
N_FOLDS = 10
K = 0.01            # add-k smoothing
ALPHA = 0.05
N_BOOT = 10000
N_PERM = 10000
SEED = 42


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

def make_folds(tokens, n_folds):
    size = len(tokens) // n_folds
    folds = []
    for i in range(n_folds):
        test = tokens[i * size:(i + 1) * size]
        train = tokens[:i * size] + tokens[(i + 1) * size:]
        folds.append((train, test))
    return folds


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


def paired_permutation_test(a, b, rng):
    # one-sided: is b lower than a?
    # Under H0 the sign of each difference is random.
    diffs = np.asarray(a) - np.asarray(b)
    observed = diffs.mean()
    signs = rng.choice([-1, 1], size=(N_PERM, len(diffs)))
    perm_means = (signs * diffs).mean(axis=1)
    return (np.sum(perm_means >= observed) + 1) / (N_PERM + 1)


def run_experiment(folds, training_data):
    # every N is scored on the same test positions, so the comparison is fair
    start = max(N_VALUES) - 1
    results = {n: [] for n in N_VALUES}

    for train, test in folds:
        vocab = set(train) | {"<UNK>"}
        for n in N_VALUES:
            model = NGramModel(n)
            model.train(train)
            training_ngrams = ngram_frequencies(train, n)
            results[n].append(originality(model, training_ngrams))

    return results


def summarize(results, rng):
    print(f"\n{'N':>2} {'mean H (bits)':>14} {'95% CI':>18} "
          f"{'perplexity':>11}")
    summary = {}
    for n in N_VALUES:
        mean = float(np.mean(results[n]))
        lo, hi = bootstrap_ci(results[n], rng)
        summary[n] = {"mean": mean, "ci": [float(lo), float(hi)],
                      "folds": results[n]}
        ci = f"[{lo:.3f}, {hi:.3f}]"
        print(f"{n:>2} {mean:>14.3f} {ci:>18} {2 ** mean:>11.1f}")
    return summary


def run_tests(results, rng):
    # N vs N+1: does the bigger model predict better?
    n_tests = len(N_VALUES) - 1
    alpha_corr = ALPHA / n_tests
    print(f"\nPaired permutation tests, Bonferroni alpha = "
          f"{ALPHA}/{n_tests} = {alpha_corr:.4f}")
    tests = []
    for a, b in zip(N_VALUES, N_VALUES[1:]):
        p = paired_permutation_test(results[a], results[b], rng)
        diff = np.mean(results[a]) - np.mean(results[b])
        verdict = "reject H0" if p < alpha_corr else "keep H0"
        tests.append({"from": a, "to": b, "improvement_bits": float(diff),
                      "p": float(p), "verdict": verdict})
        print(f"N={a} -> N={b}: improvement {diff:+.3f} bits, "
              f"p = {p:.4f}  ({verdict})")
    return tests, alpha_corr


def save_results(summary, tests, alpha_corr):
    os.makedirs("results", exist_ok=True)
    with open("results/sq3_originality.json", "w") as f:
        json.dump({"k": K, "folds": N_FOLDS, "alpha_corrected": alpha_corr,
                   "summary": summary, "tests": tests}, f, indent=2)


def plot_results(summary):
    means = [summary[n]["mean"] for n in N_VALUES]
    err = [[summary[n]["mean"] - summary[n]["ci"][0] for n in N_VALUES],
           [summary[n]["ci"][1] - summary[n]["mean"] for n in N_VALUES]]

    os.makedirs("graphs", exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.errorbar(N_VALUES, means, yerr=err, fmt="o-", capsize=4)
    plt.xticks(N_VALUES)
    plt.xlabel("N-gram size (N)")
    plt.ylabel("Originality of generated text")
    plt.title("SQ3: prediction of unseen text (lower is better)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graphs/sq3_originality.png", dpi=150)


def main():
    rng = np.random.default_rng(SEED)
    tokens = load_tokens(DATA_FILE)
    folds = make_folds(tokens, N_FOLDS)
    fold_size = len(tokens) // N_FOLDS
    print(f"{len(tokens)} tokens, {N_FOLDS} folds of ~{fold_size} test tokens")

    results = run_experiment(folds, tokens)
    summary = summarize(results, rng)
    tests, alpha_corr = run_tests(results, rng)
    save_results(summary, tests, alpha_corr)
    plot_results(summary)

    print("\nSaved graphs/sq4_cross_entropy.png and "
          "results/sq4_cross_entropy.json")


if __name__ == "__main__":
    main()
