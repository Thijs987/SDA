# This file runs the experiment for the third subquestion.
# It calculates the originality of the text model on different ngram sizes.
import os
import sys
import json
import random

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import NGramModel  # noqa: E402
from preprocess import load_tokens  # noqa: E402

# Experiment parameters
DATA_FILE = "data/text_only.txt"
N_VALUES = [1, 2, 3, 4, 5]
N_FOLDS = 10
TEXT_LENGTH = 10000
CHECK_N = 8
ALPHA = 0.05
N_BOOT = 10000
N_PERM = 10000
SEED = 42



# Make n_folds folds of tokens.
def make_folds(tokens, n_folds):
    size = len(tokens) // n_folds
    folds = []
    for i in range(n_folds):
        test = tokens[i * size:(i + 1) * size]
        train = tokens[:i * size] + tokens[(i + 1) * size:]
        folds.append((train, test))
    return folds


# Make a lisr of all ngrams in tokens.
def all_ngrams(tokens, n):
    """Return all overlapping N-grams."""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


# Calculate the orginality of the generated ngrams comparsd to the training ngrams.
def originality(generated, training):
    """Fraction of n-grams in the text that are not in the training data."""
    original_keys = sum(1 for key in generated if key not in training)
    return original_keys / len(generated)


# Bootstrap values using rng.
def bootstrap_ci(values, rng):
    values = np.asarray(values)
    samples = rng.choice(values, size=(N_BOOT, len(values)), replace=True)
    means = samples.mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


# Paired permutation test on a and b.
def paired_permutation_test(a, b, rng):
    # one-sided: is b lower than a?
    # Under H0 the sign of each difference is random.
    diffs = np.asarray(a) - np.asarray(b)
    observed = diffs.mean()
    signs = rng.choice([-1, 1], size=(N_PERM, len(diffs)))
    perm_means = (signs * diffs).mean(axis=1)
    return (np.sum(perm_means >= observed) + 1) / (N_PERM + 1)


# Generate a text from the text model with length length.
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


# Calculates the originality of generated and human texts of all folds.
def run_experiment(folds):
    results = {n: [] for n in N_VALUES}
    baseline = []

    for train, test in folds:
        training_ngrams = set(all_ngrams(train, CHECK_N))
        baseline.append(originality(set(all_ngrams(test, CHECK_N)), training_ngrams))
        for n in N_VALUES:
            model = NGramModel(n)
            model.train(train)
            generated = generate_fixed_length(model, list(model.transitions.keys()), TEXT_LENGTH)
            results[n].append(originality(all_ngrams(generated, CHECK_N), training_ngrams))

    return results, baseline


# Summarizes the results from the experiment.
def summarize(results, baseline, rng):
    print(f"\n{'N':>3} {'Mean originality':>20} {'95% CI':>22}")
    print(f"Real-text baseline: {np.mean(baseline) * 100:.2f}%") 
    summary = {}
    for n in N_VALUES:
        mean = float(np.mean(results[n]))
        lo, hi = bootstrap_ci(results[n], rng)
        summary[n] = {"mean": mean, "ci": [float(lo), float(hi)],
                      "folds": results[n]}
        ci = f"[{lo * 100:.3f}, {hi * 100:.3f}]"
        print(f"Generated text {n}-gram mean originality: {mean * 100:.2f}%")
    return summary


# Runs the tests on the results.
def run_tests(results, rng):
    n_tests = len(N_VALUES) - 1
    alpha_corr = ALPHA / n_tests
    print(f"\nPaired permutation tests, Bonferroni alpha = "
          f"{ALPHA}/{n_tests} = {alpha_corr:.4f}")
    tests = []
    for a, b in zip(N_VALUES, N_VALUES[1:]):
        p = paired_permutation_test(results[a], results[b], rng)
        diff = np.mean(results[a]) - np.mean(results[b])
        verdict = "reject H0" if p < alpha_corr else "keep H0"
        tests.append({"from": a, "to": b, "drop": float(diff),
                      "p": float(p), "verdict": verdict})
        print(f"N={a} -> N={b}: originality drops {diff * 100:+.2f} "
              f"points, p = {p:.4f}  ({verdict})")
    return tests, alpha_corr


# Saves the results of the summary, baseline, tests, and alpha_corr to sq3_originality.json.
def save_results(summary, baseline, tests, alpha_corr):
    os.makedirs("results", exist_ok=True)
    with open("results/sq3_originality.json", "w") as f:
        json.dump(
            {
                "folds": N_FOLDS,
                "text_length": TEXT_LENGTH,
                "check_n": CHECK_N,
                "alpha_corrected": alpha_corr,
                "baseline": float(np.mean(baseline)),
                "summary": summary,
                "tests": tests
            },
            f, indent=2)


# Makes a plot of the summary and saves it to sq3_originality.png.
def plot_results(summary, baseline):
    means = [summary[n]["mean"] * 100 for n in N_VALUES]
    err = [[(summary[n]["mean"] - summary[n]["ci"][0]) * 100 for n in N_VALUES],
           [(summary[n]["ci"][1] - summary[n]["mean"]) * 100 for n in N_VALUES]]

    os.makedirs("graphs", exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.axhline(np.mean(baseline) * 100, color="green", ls=":", label="Real unseen text")
    plt.errorbar(N_VALUES, means, yerr=err, fmt="o-", capsize=4, label="Generated text")
    plt.xticks(N_VALUES)
    plt.ylim(0, 105)
    plt.xlabel("N-gram size (N)")
    plt.ylabel(f"New {CHECK_N}-grams (%)")
    plt.title("SQ3: originality of generated text (higher is better)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graphs/sq3_originality.png", dpi=150)


def main():
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    tokens = load_tokens(DATA_FILE)
    folds = make_folds(tokens, N_FOLDS)
    fold_size = len(tokens) // N_FOLDS
    print(f"{len(tokens)} tokens, {N_FOLDS} folds of ~{fold_size} tokens")

    results, baseline = run_experiment(folds)
    print(results)
    summary = summarize(results, baseline, rng)
    tests, alpha_corr = run_tests(results, rng)
    save_results(summary, baseline, tests, alpha_corr)
    plot_results(summary, baseline)

    print("\nSaved graphs/sq3_originality.png and "
          "results/sq3_originality.json")


if __name__ == "__main__":
    main()
