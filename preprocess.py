# Evan Yazji - 14382202
# SDA project, Team 1 - shared tokenization for all subquestions
#
# Usage:  from preprocess import load_tokens
#         tokens = load_tokens("data/text_only.txt")

import re


def load_tokens(path):
    with open(path, "rb") as f:
        text = f.read().replace(b"\x00", b"").decode("ascii", "ignore")

    # glue words that were split over two lines: "execu-\ntion" -> "execution"
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = text.lower()
    return re.findall(r"[a-z0-9]+|[.,;:!?()]", text)


if __name__ == "__main__":
    tokens = load_tokens("data/text_only.txt")
    print(len(tokens), "tokens")
    print(" ".join(tokens[:50]))
