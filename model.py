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

        self.transitions = defaultdict(Counter)

    def train(self, tokens):

        # Count individual words
        self.word_counts.update(tokens)

        # Extract N-grams
        for i in range(len(tokens) - self.n + 1):

            ngram = tuple(tokens[i:i + self.n])

            context = ngram[:-1]
            word = ngram[-1]

            # Store frequencies of the N-grams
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

        if count == 0:
            return 0

        return self.ngram_counts[ngram] / count

    def predict_next(self, context):

        context = tuple(context)

        candidates = self.transitions.get(context)

        # Stop if the context is unknown
        if not candidates:
            return None

        words = list(candidates.keys())
        weights = list(candidates.values())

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

    # Tokenization
    tokens = args.text.split()

    model = NGramModel(args.n)
    model.train(tokens)

    # Generate text
    seed = tokens[:args.n - 1]

    generated = model.generate(seed, args.length)

    print("\nGenerated text:")
    print(" ".join(generated))


if __name__ == "__main__":
    main()
