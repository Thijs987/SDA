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
RESULTS_FILE = ROOT / "results/sq1_similarity.json"
GRAPH_FILE = ROOT / "graphs/sq1_similarity.png"

N_VALUES = [1, 2, 3, 4, 5]
N_FOLDS = 10
N_TEXTS = 20
TEXT_LENGTH = 1000
EVALUATION_N = 2
B = 10000
N_SHUFFLES = 100
SEED = 42

rng = np.random.default_rng(SEED)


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


def cosine_similarity(a, b):
    """Calculate cosine similarity between two frequency dictionaries."""

    # Calculate the dot product
    dot_product = 0

    for k in a:
        dot_product += a[k] * b.get(k, 0)

    # Calculate the Euclidean norms
    norm_a = np.sqrt(sum(v**2 for v in a.values()))
    norm_b = np.sqrt(sum(v**2 for v in b.values()))

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Empty frequency distribution")

    return dot_product / (norm_a * norm_b)


def make_folds(tokens, n_folds):
    """Create training and test sets using contiguous token folds."""

    size = len(tokens) // n_folds
    folds = []

    for i in range(n_folds):

        # Select the test set
        test = tokens[i * size:(i + 1) * size]

        # Use the remaining tokens for training
        train = tokens[:i * size] + tokens[(i + 1) * size:]

        folds.append((train, test))

    return folds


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


def bootstrap_ci(scores, B=10000):
    """Calculate a 95% bootstrap confidence interval across fixed folds."""

    # Rows represent folds and columns represent generated texts
    scores = np.array(scores)
    n_folds, n_texts = scores.shape

    bootstrap_means = np.zeros(B)

    for fold_scores in scores:

        # Resample texts within each fixed fold
        samples = rng.choice(
            fold_scores,
            size=(B, n_texts),
            replace=True
        )

        fold_means = np.mean(samples, axis=1)
        bootstrap_means += fold_means

    # Average the bootstrap means across all folds
    bootstrap_means /= n_folds

    lower = np.percentile(bootstrap_means, 2.5)
    upper = np.percentile(bootstrap_means, 97.5)

    return lower, upper


def shuffled_baseline(generated_tokens, reference_freqs):
    """Measure similarity under random token ordering."""

    shuffled_scores = []

    for i in range(N_SHUFFLES):

        # Preserve token frequencies but randomize their order
        shuffled = rng.permutation(generated_tokens)

        shuffled_freqs = ngram_frequencies(shuffled, EVALUATION_N)
        similarity = cosine_similarity(shuffled_freqs, reference_freqs)

        shuffled_scores.append(similarity)

    return np.mean(shuffled_scores)


def real_text_baseline(test_tokens, reference_freqs, length):
    """Compare two non-overlapping real text fragments."""

    if len(test_tokens) < 2 * length:
        raise ValueError("Test set is too small")

    # The first fragment is already used as the reference
    real_text = test_tokens[length:2 * length]
    real_freqs = ngram_frequencies(real_text, EVALUATION_N)

    return cosine_similarity(real_freqs, reference_freqs)


def run_experiment(tokens):
    """Train and evaluate all model sizes across all folds."""

    folds = make_folds(tokens, N_FOLDS)

    generated_results = {}
    shuffled_results = {}
    real_results = []

    for n in N_VALUES:
        generated_results[n] = []
        shuffled_results[n] = []

    for fold_id, (train, test) in enumerate(folds):

        print(f"\nFold {fold_id + 1}/{N_FOLDS}", flush=True)

        # Select a held-out reference of the same length
        reference = test[:TEXT_LENGTH]
        reference_freqs = ngram_frequencies(reference, EVALUATION_N)

        # Calculate the real-text baseline once per fold
        real_score = real_text_baseline(
            test, reference_freqs, TEXT_LENGTH
        )

        real_results.append(float(real_score))

        for n in N_VALUES:

            # Train the shared N-gram model
            model = NGramModel(n)
            model.train(train)

            contexts = list(model.transitions.keys())

            similarities = []
            shuffled_similarities = []

            for i in range(N_TEXTS):

                # Generate a text of fixed length
                generated = generate_fixed_length(
                    model, contexts, TEXT_LENGTH
                )

                # Calculate generated text similarity
                generated_freqs = ngram_frequencies(
                    generated, EVALUATION_N
                )

                similarity = cosine_similarity(
                    generated_freqs, reference_freqs
                )

                similarities.append(float(similarity))

                # Calculate the shuffled-text null model
                shuffled_score = shuffled_baseline(
                    generated, reference_freqs
                )

                shuffled_similarities.append(float(shuffled_score))

            # Preserve the individual scores for each fold
            generated_results[n].append(similarities)
            shuffled_results[n].append(shuffled_similarities)

            print(
                f"N = {n} | "
                f"Generated: {np.mean(similarities):.4f} | "
                f"Shuffled: {np.mean(shuffled_similarities):.4f} | "
                f"Real: {real_score:.4f}",
                flush=True
            )

    return generated_results, shuffled_results, real_results


def summarize(generated_results, shuffled_results, real_results):
    """Calculate descriptive statistics and confidence intervals."""

    summary = {}
    mean_real = np.mean(real_results)

    print("\n" + "=" * 50)
    print("FINAL RESULTS")
    print("=" * 50)

    for n in N_VALUES:

        generated_scores = np.array(generated_results[n])
        shuffled_scores = np.array(shuffled_results[n])

        # Calculate means and sample standard deviation
        mean_generated = np.mean(generated_scores)
        mean_shuffled = np.mean(shuffled_scores)
        sd_generated = np.std(generated_scores, ddof=1)

        # Calculate bootstrap confidence intervals
        lower, upper = bootstrap_ci(generated_scores, B)

        shuffled_lower, shuffled_upper = bootstrap_ci(
            shuffled_scores, B
        )

        improvement = mean_generated - mean_shuffled

        summary[n] = {
            "mean_generated": float(mean_generated),
            "sd_generated": float(sd_generated),
            "generated_ci": [float(lower), float(upper)],
            "mean_shuffled": float(mean_shuffled),
            "shuffled_ci": [
                float(shuffled_lower),
                float(shuffled_upper)
            ],
            "improvement": float(improvement),
            "mean_real": float(mean_real)
        }

        print(f"\nN = {n}")
        print(f"Mean generated: {mean_generated:.4f}")
        print(f"Standard deviation: {sd_generated:.4f}")
        print(f"95% CI: [{lower:.4f}, {upper:.4f}]")
        print(f"Mean shuffled: {mean_shuffled:.4f}")

        print(
            f"Shuffled 95% CI: "
            f"[{shuffled_lower:.4f}, {shuffled_upper:.4f}]"
        )

        print(f"Improvement: {improvement:.4f}")
        print(f"Mean real: {mean_real:.4f}")

    return summary


def plot_results(summary):
    """Visualize generated, shuffled and real-text similarities."""

    model_sizes = sorted(summary.keys())

    generated_means = []
    generated_lower = []
    generated_upper = []

    shuffled_means = []
    shuffled_lower = []
    shuffled_upper = []

    # Extract means and confidence intervals
    for n in model_sizes:

        result = summary[n]

        generated_means.append(result["mean_generated"])
        generated_lower.append(result["generated_ci"][0])
        generated_upper.append(result["generated_ci"][1])

        shuffled_means.append(result["mean_shuffled"])
        shuffled_lower.append(result["shuffled_ci"][0])
        shuffled_upper.append(result["shuffled_ci"][1])

    # The real-text baseline is independent of model size
    real_mean = summary[model_sizes[0]]["mean_real"]

    plt.figure(figsize=(9, 6))

    # Generated text similarity
    plt.plot(
        model_sizes,
        generated_means,
        marker="o",
        color="tab:blue",
        label="Generated text"
    )

    plt.fill_between(
        model_sizes,
        generated_lower,
        generated_upper,
        color="tab:blue",
        alpha=0.20,
        label="95% bootstrap CI"
    )

    # Shuffled-text null model
    plt.plot(
        model_sizes,
        shuffled_means,
        marker="s",
        linestyle="--",
        color="tab:orange",
        label="Shuffled null model"
    )

    plt.fill_between(
        model_sizes,
        shuffled_lower,
        shuffled_upper,
        color="tab:orange",
        alpha=0.20
    )

    # Real-text reference benchmark
    plt.axhline(
        real_mean,
        linestyle=":",
        color="tab:green",
        label="Real-text baseline"
    )

    plt.xlabel("N-gram model size")
    plt.ylabel("Mean bigram cosine similarity")
    plt.title("Effect of N-gram Size on Statistical Similarity")

    plt.xticks(model_sizes)
    plt.ylim(bottom=0)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    # Save the figure as PNG
    GRAPH_FILE.parent.mkdir(exist_ok=True)

    plt.savefig(GRAPH_FILE, dpi=300)
    print("Graph saved to:", GRAPH_FILE)

    plt.show()


def main():

    # Initialize random generators for reproducibility
    global rng

    random.seed(SEED)
    rng = np.random.default_rng(SEED)

    # Load tokens using the shared preprocessing function
    tokens = load_tokens(DATA_FILE)

    print("SQ1: Statistical similarity")
    print("Number of tokens:", len(tokens))
    print("Number of folds:", N_FOLDS)
    print("Texts per model per fold:", N_TEXTS)

    # Run the experiment
    generated_results, shuffled_results, real_results = (
        run_experiment(tokens)
    )

    # Summarize the results
    summary = summarize(
        generated_results,
        shuffled_results,
        real_results
    )

    # Store parameters and results
    output = {
        "parameters": {
            "model_sizes": N_VALUES,
            "n_folds": N_FOLDS,
            "n_texts": N_TEXTS,
            "text_length": TEXT_LENGTH,
            "evaluation_n": EVALUATION_N,
            "bootstrap_repetitions": B,
            "n_shuffles": N_SHUFFLES,
            "seed": SEED
        },
        "generated_scores": generated_results,
        "shuffled_scores": shuffled_results,
        "real_scores": real_results,
        "summary": summary
    }

    # Save results as JSON
    RESULTS_FILE.parent.mkdir(exist_ok=True)

    with open(RESULTS_FILE, "w") as f:
        json.dump(output, f, indent=4)

    print("\nResults saved to:", RESULTS_FILE)

    # Generate and save the figure
    plot_results(summary)


if __name__ == "__main__":
    main()