"""
Vocabulary class: builds a word<->index mapping from training captions,
and converts captions to/from token-id sequences.
"""

import re
import json
from collections import Counter

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def simple_tokenize(caption: str):
    """
    Lowercase + strip punctuation + split on whitespace.
    Good enough for caption-style short sentences.
    """
    caption = caption.lower().strip()
    caption = re.sub(r"[^a-z0-9\s]", "", caption)
    tokens = caption.split()
    return tokens


class Vocabulary:
    def __init__(self, min_freq: int = config.MIN_WORD_FREQ):
        self.min_freq = min_freq
        self.word2idx = {}
        self.idx2word = {}
        self._build_special_tokens()

    def _build_special_tokens(self):
        specials = [config.PAD_TOKEN, config.START_TOKEN,
                    config.END_TOKEN, config.UNK_TOKEN]
        for i, tok in enumerate(specials):
            self.word2idx[tok] = i
            self.idx2word[i] = tok

    def build(self, captions: list):
        """captions: list of raw caption strings from the training set."""
        counter = Counter()
        for cap in captions:
            counter.update(simple_tokenize(cap))

        next_idx = len(self.word2idx)
        for word, freq in counter.items():
            if freq >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = next_idx
                self.idx2word[next_idx] = word
                next_idx += 1

        print(f"[Vocabulary] Built vocab with {len(self.word2idx)} tokens "
              f"(min_freq={self.min_freq})")

    def encode(self, caption: str, max_len: int = config.MAX_CAPTION_LEN):
        """
        Returns a list[int] of token ids: <start> ... tokens ... <end> <pad>...
        Truncates to max_len if needed (always keeps the <end> token).
        """
        tokens = simple_tokenize(caption)
        tokens = tokens[: max_len - 2]  # leave room for start/end
        ids = [self.word2idx[config.START_TOKEN]]
        for tok in tokens:
            ids.append(self.word2idx.get(tok, self.word2idx[config.UNK_TOKEN]))
        ids.append(self.word2idx[config.END_TOKEN])

        # pad
        while len(ids) < max_len:
            ids.append(self.word2idx[config.PAD_TOKEN])

        return ids

    def decode(self, ids: list, strip_special: bool = True):
        words = []
        for i in ids:
            word = self.idx2word.get(int(i), config.UNK_TOKEN)
            if strip_special and word in (config.PAD_TOKEN, config.START_TOKEN):
                continue
            if word == config.END_TOKEN:
                break
            words.append(word)
        return " ".join(words)

    def __len__(self):
        return len(self.word2idx)

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"word2idx": self.word2idx, "min_freq": self.min_freq}, f)

    @classmethod
    def load(cls, path: str):
        with open(path, "r") as f:
            data = json.load(f)
        vocab = cls(min_freq=data.get("min_freq", config.MIN_WORD_FREQ))
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = {int(v): k for k, v in vocab.word2idx.items()}
        return vocab
