"""N-gram model.

Learns which word follows which context (the previous N-1 words) from a
training text, and generates new text by sampling from those counts.

Command-line example:
    python model.py "the cat sat on the mat" --n 2 --length 20
"""

from collections import Counter, defaultdict
import random
import argparse


class NGramModel:

    def __init__(self, n):
        if n < 1:
            raise ValueError("N must be at least 1")

        self.n = n

        self.word_counts = Counter()
        self.ngram_counts = Counter()
        self.context_counts = Counter()

        # context -> Counter of the words that followed it in training
        self.transitions = defaultdict(Counter)

    def train(self, tokens):

        self.word_counts.update(tokens)

        for i in range(len(tokens) - self.n + 1):

            ngram = tuple(tokens[i:i + self.n])

            # For N=1 the context is an empty tuple, so the model
            # simply samples from the overall word distribution
            context = ngram[:-1]
            word = ngram[-1]

            self.ngram_counts[ngram] += 1
            self.context_counts[context] += 1
            self.transitions[context][word] += 1

    def marginal_probability(self, word):

        total = sum(self.word_counts.values())

        if total == 0:
            return 0

        return self.word_counts[word] / total

    def conditional_probability(self, word, context):

        context = tuple(context)
        ngram = context + (word,)

        count = self.context_counts[context]

        # Unseen context: return 0 instead of dividing by zero
        # (no smoothing is applied)
        if count == 0:
            return 0

        return self.ngram_counts[ngram] / count

    def predict_next(self, context):

        context = tuple(context)

        # .get() avoids adding empty entries to the defaultdict
        candidates = self.transitions.get(context)

        # Without training data for this context there is nothing to sample
        if not candidates:
            return None

        words = list(candidates.keys())
        weights = list(candidates.values())

        # Sample proportionally to the counts, so frequent continuations
        # are chosen more often, as in the training text
        return random.choices(
            words,
            weights=weights,
            k=1
        )[0]

    def generate(self, seed, length):

        tokens = list(seed)

        for _ in range(length):

            if self.n == 1:
                context = ()
            else:
                context = tokens[-(self.n - 1):]

            next_word = self.predict_next(context)

            # Dead end: the output can be shorter than requested
            if next_word is None:
                break

            tokens.append(next_word)

        return tokens


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("text", type=str)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--length", type=int, default=1000)

    args = parser.parse_args()

    tokens = args.text.split()

    model = NGramModel(args.n)
    model.train(tokens)

    # The seed must be a context that occurs in the training text
    seed = tokens[:args.n - 1]

    generated = model.generate(seed, args.length)

    print("\nGenerated text:")
    print(" ".join(generated))


if __name__ == "__main__":
    main()
