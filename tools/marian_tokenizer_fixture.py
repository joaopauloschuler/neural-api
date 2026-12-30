#!/usr/bin/env python3
"""Generate the tiny source.spm + vocab.json pair and the pinned cases of
TNeuralMarianTokenizer (tests/TestNeuralHFTokenizer.pas).

The oracle is what the Marian tokenizer of transformers does: SentencePiece
splits the text into pieces, each piece (an unknown run keeps its surface
text) is looked up in vocab.json, and </s> is appended. The model is trained
with the identity rule to stay below 2 KB, so the nmt_nfkc rule of the real
checkpoints is applied to the text beforehand.

vocab.json differs from the .spm pieces as the published ones do: it holds
the surfaces "#" and "\u00e9" that no source piece covers, target-only
pieces, and lacks one source piece.

An existing .spm is reused, so a new run only refreshes the pins.
Run from the repo root:  python3 tools/marian_tokenizer_fixture.py
Needs sentencepiece >= 0.2. Coded by Claude (AI).
"""
import json
import os
import tempfile

import sentencepiece as spm

FIXDIR = os.path.join(os.path.dirname(__file__), '..', 'tests', 'fixtures')
SPM_PATH = os.path.join(FIXDIR, 'tiny_marian_source.spm')
VOCAB_PATH = os.path.join(FIXDIR, 'tiny_marian_vocab.json')
CASES_PATH = os.path.join(FIXDIR, 'tiny_marian_tokenizer_cases.json')

CORPUS = [
    'the cat sat on the mat and the dog sat on the log',
    'the rat ran to the cat and the cat ran to the mat',
    'she is reading and he is writing and they are eating 1 2 3 .',
    'a cat a hat a bat a rat a mat a sat a fat cat',
    'nation station relation creation foundation information fi',
] * 4

MISSING_PIECE = '\u2581mat'
SURFACES = ['#', '\u00e9']
TARGET_ONLY = ['\u2581Katze', '\u2581sch\u00f6n', 'e', 'n']

TEXTS = [
    'the cat sat on the log',
    'the dog and the mat',               # a source piece vocab.json lacks
    'cat # mat',                         # an unknown surface in vocab.json
    'cat ## mat',                        # one unknown run, not two surfaces
    '#cat\u00e9#',
    'cafe\u0301',                        # NFKC composes the surface
    'the \u4f60\u597d cat',              # an unknown surface nowhere
    'the</s>cat <unk> <pad> <s>',        # typed special tokens
    ' the \t cat\r\n\u200bsat\u00a0\u3000on\ufeff ',
    '\ufb01 \u2460\u00b2 \uff43\uff41\uff54\u2026',  # compatibility forms
    '\u2581the\u2581cat\ufffd',
    '',
    ' \u200b ',
]


def train():
    with tempfile.TemporaryDirectory() as folder:
        corpus = os.path.join(folder, 'corpus.txt')
        with open(corpus, 'w') as f:
            f.write('\n'.join(CORPUS))
        prefix = os.path.join(folder, 'source')
        spm.SentencePieceTrainer.train(
            input=corpus, model_prefix=prefix, vocab_size=50,
            model_type='unigram', character_coverage=1.0,
            normalization_rule_name='identity',
            unk_id=0, bos_id=1, eos_id=2, pad_id=-1)
        with open(prefix + '.model', 'rb') as f:
            data = f.read()
    with open(SPM_PATH, 'wb') as f:
        f.write(data)


def main():
    if not os.path.exists(SPM_PATH):
        train()
    source = spm.SentencePieceProcessor(model_file=SPM_PATH)
    pieces = [source.id_to_piece(i) for i in range(source.get_piece_size())]
    assert MISSING_PIECE in pieces
    assert not set(SURFACES + ['\u2581Katze']) & set(pieces)
    tokens = ['</s>', '<unk>'] + SURFACES
    for piece in sorted(pieces) + TARGET_ONLY:
        if piece not in tokens + ['<s>', MISSING_PIECE]:
            tokens.append(piece)
    tokens.append('<pad>')
    vocab = {token: i for i, token in enumerate(tokens)}
    with open(VOCAB_PATH, 'w') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=0)

    normalizer = spm.SentencePieceNormalizer(rule_name='nmt_nfkc')
    cases = []
    for text in TEXTS:
        # The normalizer marks spaces as U+2581; the encoder does so again.
        normalized = ' '.join(
            normalizer.normalize(text).replace('\u2581', ' ').split())
        surfaces = source.encode(normalized, out_type=str)
        ids = [vocab.get(p, vocab['<unk>']) for p in surfaces] + [0]
        cases.append({'text': text, 'ids': ids})
    decoded = [
        {'ids': [vocab[t] for t in (
            '<pad>', '\u2581Katze', '<unk>', '\u2581sch\u00f6n', 'e', '</s>')],
         'text': 'Katze sch\u00f6ne'},
        {'ids': [vocab['</s>']], 'text': ''},
    ]
    with open(CASES_PATH, 'w') as f:
        # Raw UTF-8: fpjson turns non-ASCII escapes into '?'.
        json.dump({'encode': cases, 'decode': decoded}, f,
                  ensure_ascii=False, indent=1)
    for case in cases:
        print(repr(case['text']), case['ids'],
              [tokens[i] for i in case['ids']])
    for path in (SPM_PATH, VOCAB_PATH, CASES_PATH):
        print(path, os.path.getsize(path), 'bytes')


if __name__ == '__main__':
    main()
