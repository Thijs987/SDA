"""SQ2: Does the length of the generated text affect statistical similarity?
 
Text of different lengths is generated with N-gram models of different sizes
and compared with held-out real text of the same length, using the cosine
similarity of bigram frequencies.
One baseline puts the scores in context:
  - a second real text fragment (benchmark: how similar real text is)
 
Run from the project root:
    python Experiments/sq2_length_similarity.py
Results are saved to results/ (JSON) and graphs/ (PNG).
"""

import sys
import random
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Import shared project files
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import NGramModel
from preprocess import load_tokens


# Experiment parameters
DATA_FILE = ROOT / "data/text_only.txt"
RESULTS_FILE = ROOT / "results/sq2_length_similarity.json"
GRAPH_FILE = ROOT / "graphs/sq2_length_similarity.png"

N_VALUES = [1, 2, 3, 4, 5]
# Main variable of SQ2: number of tokens per generated text, from short to
# long, to see how length affects similarity and whether it levels off
TEXT_LENGTHS = [50, 100, 250, 500, 1000, 2500, 5000]
N_FOLDS = 10         # every part of the corpus is used once as unseen test data
N_TEXTS = 20         
EVALUATION_N = 2     # compare word pairs (bigrams) for every model size, so
                     # all models are judged on the same scale
B = 10000            # bootstrap repetitions
SEED = 42            # fixed seed so results can be reproduced

rng = np.random.default_rng(SEED)


def all_ngrams(tokens, n):
    """Return all overlapping N-grams."""
    if len(tokens) < n:
        return []
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def ngram_frequencies(tokens, n):
    """Count the occurrences of each N-gram."""
    freqs = {}
    for n_gram in all_ngrams(tokens, n):
        freqs[n_gram] = freqs.get(n_gram, 0) + 1
    return freqs


def cosine_similarity(a, b):
    """Calculate cosine similarity between two frequency dictionaries."""
    if not a or not b:
        return 0.0
    
    # Only N-grams in a can contribute, because missing ones in b count as 0
    dot_product = sum(a[k] * b.get(k, 0) for k in a)
    norm_a = np.sqrt(sum(v ** 2 for v in a.values()))
    norm_b = np.sqrt(sum(v ** 2 for v in b.values()))

    # Avoid division by zero
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(dot_product / (norm_a * norm_b))


def make_folds(tokens, n_folds):
    """Create training and test sets using contiguous token folds."""
    size = len(tokens) // n_folds
    folds = []

    for i in range(n_folds):
        # Contiguous blocks keep the word order of the test text intact
        test = tokens[i * size:(i + 1) * size]
        train = tokens[:i * size] + tokens[(i + 1) * size:]
        folds.append((train, test))

    return folds


def generate_fixed_length(model, contexts, length, max_attempts=100):
    """Generate a text containing exactly the requested number of tokens."""
    valid_contexts = [c for c in contexts if len(c) < length]
    if not valid_contexts:
        valid_contexts = contexts

    for _ in range(max_attempts):
        # Start from a context seen in training, so generation
        # does not begin in a dead end
        seed = random.choice(valid_contexts)
        steps = max(0, length - len(seed))
        generated = model.generate(seed, steps)

        # Generation stops early at an unknown context, so we retry.
        # Longer output is cut off to get exactly the requested length.
        if len(generated) >= length:
            return generated[:length]

    raise RuntimeError(
        f"Could not generate {length} tokens with N={model.n}"
    )


def bootstrap_ci(scores, b=10000):
    """Calculate a 95% bootstrap confidence interval across fixed folds."""
    # Rows are folds, columns are generated texts
    scores = np.asarray(scores)
    n_folds, n_texts = scores.shape
    bootstrap_means = np.zeros(b)

    for fold_scores in scores:
        # Resample within each fold, so the fold structure is kept
        # and folds are not mixed together
        samples = rng.choice(fold_scores, size=(b, n_texts), replace=True)
        bootstrap_means += np.mean(samples, axis=1)

    bootstrap_means /= n_folds
    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
    return float(lower), float(upper)


def real_text_baseline(test_tokens, reference_freqs, length):
    """Compare two non-overlapping real text fragments of equal length."""
    if len(test_tokens) < 2 * length:
        raise ValueError(
            f"Test set ({len(test_tokens)} tokens) is too small for length={length}"
        )

    # Use the fragment after the reference, otherwise the reference
    # would be compared with itself and always score 1
    real_text = test_tokens[length:2 * length]
    real_freqs = ngram_frequencies(real_text, EVALUATION_N)
    return cosine_similarity(real_freqs, reference_freqs)


def run_experiment(tokens):
    """Train models and evaluate across folds, N values, and text lengths."""
    folds = make_folds(tokens, N_FOLDS)

    # generated_results[n][length] -> list of folds (each fold is a list of N_TEXTS scores)
    generated_results = {
        n: {length: [] for length in TEXT_LENGTHS} for n in N_VALUES
    }
    # real_results[length] -> list of scores across folds
    real_results = {length: [] for length in TEXT_LENGTHS}

    for fold_id, (train, test) in enumerate(folds):
        print(f"\nFold {fold_id + 1}/{N_FOLDS}", flush=True)

        # Precompute reference and real-text baseline per length so comparison is fair
        length_references = {}
        for length in TEXT_LENGTHS:
            reference = test[:length]
            reference_freqs = ngram_frequencies(reference, EVALUATION_N)
            real_score = real_text_baseline(test, reference_freqs, length)
            length_references[length] = reference_freqs
            real_results[length].append(float(real_score))

        for n in N_VALUES:
            # Train once per fold and reuse the model for all lengths
            model = NGramModel(n)
            model.train(train)
            contexts = list(model.transitions.keys())

            # Only the length varies here: same model and training data
            for length in TEXT_LENGTHS:
                reference_freqs = length_references[length]
                similarities = []

                for _ in range(N_TEXTS):
                    generated = generate_fixed_length(model, contexts, length)
                    gen_freqs = ngram_frequencies(generated, EVALUATION_N)
                    sim = cosine_similarity(gen_freqs, reference_freqs)
                    similarities.append(float(sim))

                # Keep scores per fold, as the bootstrap resamples within folds
                generated_results[n][length].append(similarities)

                print(
                    f"N={n} | len={length:>4} | "
                    f"Gen: {np.mean(similarities):.4f} | "
                    f"Real(len): {real_results[length][-1]:.4f}",
                    flush=True
                )

    return generated_results, real_results


def summarize(generated_results, real_results):
    """Compute means, SDs, and 95% bootstrap CIs per (N, length)."""
    # The baseline depends on length, so average over folds per length
    mean_real_by_length = {
        length: float(np.mean(real_results[length]))
        for length in TEXT_LENGTHS
    }
    summary = {"mean_real_by_length": mean_real_by_length, "by_n": {}}

    print("\n" + "=" * 60)
    print("SQ2 SUMMARY: EFFECT OF GENERATED TEXT LENGTH")
    print("=" * 60)
    for length in TEXT_LENGTHS:
        print(f"Real baseline (len={length:>4}): {mean_real_by_length[length]:.4f}")

    for n in N_VALUES:
        summary["by_n"][n] = {}
        print(f"\n--- N = {n} ---")
        for length in TEXT_LENGTHS:
            gen_scores = np.array(generated_results[n][length])

            mean_gen = float(np.mean(gen_scores))
            # ddof=1: sample standard deviation, as we only have a sample
            sd_gen = float(np.std(gen_scores, ddof=1))
            lo_gen, hi_gen = bootstrap_ci(gen_scores, B)

            summary["by_n"][n][length] = {
                "mean_generated": mean_gen,
                "sd_generated": sd_gen,
                "generated_ci": [lo_gen, hi_gen],
                "mean_real": mean_real_by_length[length],
            }

            print(
                f"Length {length:>4}: mean={mean_gen:.4f} "
                f"95% CI [{lo_gen:.4f}, {hi_gen:.4f}] | sd={sd_gen:.4f}"
            )

    return summary


def plot_results(summary):
    """Plot cosine similarity across generated text lengths for each N."""
    # Compare each line with the baseline: a rise that the real text also
    # shows is an effect of length itself, not of better generated text
    real_means = [
        summary["mean_real_by_length"][length] for length in TEXT_LENGTHS
    ]

    plt.figure(figsize=(9, 6))

    # One line and CI band per N
    for n in N_VALUES:
        means = [
            summary["by_n"][n][length]["mean_generated"]
            for length in TEXT_LENGTHS
        ]
        lowers = [
            summary["by_n"][n][length]["generated_ci"][0]
            for length in TEXT_LENGTHS
        ]
        uppers = [
            summary["by_n"][n][length]["generated_ci"][1]
            for length in TEXT_LENGTHS
        ]

        plt.plot(TEXT_LENGTHS, means, marker="o", label=f"N = {n}")
        plt.fill_between(TEXT_LENGTHS, lowers, uppers, alpha=0.15)

    plt.plot(
        TEXT_LENGTHS,
        real_means,
        linestyle=":",
        marker="x",
        color="tab:green",
        label="Real-text baseline"
    )

    plt.xlabel("Generated text length (tokens)")
    plt.ylabel(f"Mean {EVALUATION_N}-gram cosine similarity")
    plt.title("SQ2: Effect of Generated Text Length on Statistical Similarity")
    plt.xticks(TEXT_LENGTHS)
    plt.ylim(bottom=0)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    GRAPH_FILE.parent.mkdir(exist_ok=True)
    plt.savefig(GRAPH_FILE, dpi=300)
    print("\nGraph saved to:", GRAPH_FILE)
    plt.show()


def main():
    # Reseed here so every run starts from the same random state
    global rng
    random.seed(SEED)
    rng = np.random.default_rng(SEED)

    # Shared preprocessing, so all experiments use identical tokens
    tokens = load_tokens(DATA_FILE)
    print("SQ2: Effect of text length on statistical similarity")
    print("Total tokens:", len(tokens))
    print("Folds:", N_FOLDS, "| Texts per setting:", N_TEXTS)

    generated_results, real_results = run_experiment(tokens)
    summary = summarize(generated_results, real_results)

    # Save the parameters with the results so a run can be reproduced
    output = {
        "parameters": {
            "n_values": N_VALUES,
            "text_lengths": TEXT_LENGTHS,
            "n_folds": N_FOLDS,
            "n_texts": N_TEXTS,
            "evaluation_n": EVALUATION_N,
            "bootstrap_repetitions": B,
            "seed": SEED,
        },
        "generated_scores": generated_results,
        "real_scores_by_length": real_results,
        "summary": summary,
    }

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("Results saved to:", RESULTS_FILE)
    plot_results(summary)


if __name__ == "__main__":
    main()