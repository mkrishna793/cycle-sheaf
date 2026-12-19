#!/usr/bin/env python3
"""
ApexGen-25M Chemical SMILES Tokenizer & Stoichiometric Budget Engine
====================================================================
64-token TPU-tile-aligned chemical vocabulary (`VOCAB_SIZE = 64`, `MAX_SEQ_LEN = 192`),
supporting both `<GEN>` (pure zero-seed de novo) and `<EDIT>` (multi-hop analog editing),
plus deterministic `[L, 16]` running stoichiometric state & hard formula-budget logit masking.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
GEN_ID = 3
EDIT_ID = 4
SEP_ID = 5
UNK_ID = 6

SPECIAL_TOKENS: Tuple[str, ...] = ("<PAD>", "<BOS>", "<EOS>", "<GEN>", "<EDIT>", "<SEP>", "<UNK>")

MULTI_TOKENS: Tuple[str, ...] = (
    "Cl", "Br", "[nH]", "[O-]", "[N+]", "[S+]", "[P+]", "[NH+]", "[NH2+]", "[NH3+]",
    "[n+]", "[o+]", "[s+]", "[CH-]", "[C-]", "%10", "%11", "%12", "@@",
)

SINGLE_TOKENS: Tuple[str, ...] = (
    "C", "c", "N", "n", "O", "o", "P", "p", "S", "s", "F", "I", "H", "B", "b",
    "(", ")", "=", "#", ":", "-", "+", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "[", "]", ".", "/", "\\", "@",
)

# 7 + 19 + 37 = 63 + 1 reserved = 64 (exact TPU MXU tile multiple)
VOCAB: Tuple[str, ...] = SPECIAL_TOKENS + MULTI_TOKENS + SINGLE_TOKENS + ("<RES_0>",)
VOCAB_SIZE = len(VOCAB)  # 64
MAX_SEQ_LEN = 192

TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
ID_TO_TOKEN: Dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB)}

# Multi-char tokens sorted longest-first for greedy matching
_MULTI_SORTED: Tuple[str, ...] = tuple(sorted(MULTI_TOKENS, key=lambda x: -len(x)))

# Heavy element index in 10-element vector [C, H, N, O, P, S, F, Cl, Br, I] (-1 => non-heavy)
TOKEN_HEAVY_ELEM: np.ndarray = np.full(VOCAB_SIZE, -1, dtype=np.int64)
_ELEM_MAP: Dict[str, int] = {
    "C": 0, "c": 0, "[CH-]": 0, "[C-]": 0,
    "N": 2, "n": 2, "[nH]": 2, "[N+]": 2, "[NH+]": 2, "[NH2+]": 2, "[NH3+]": 2, "[n+]": 2,
    "O": 3, "o": 3, "[O-]": 3, "[o+]": 3,
    "P": 4, "p": 4, "[P+]": 4,
    "S": 5, "s": 5, "[S+]": 5, "[s+]": 5,
    "F": 6, "Cl": 7, "Br": 8, "I": 9,
}
for _t, _e in _ELEM_MAP.items():
    TOKEN_HEAVY_ELEM[TOKEN_TO_ID[_t]] = _e

_OPEN_PAREN_ID = TOKEN_TO_ID["("]
_CLOSE_PAREN_ID = TOKEN_TO_ID[")"]
_DBL_ID = TOKEN_TO_ID["="]
_TRP_ID = TOKEN_TO_ID["#"]
_RING_IDS: Dict[int, int] = {
    TOKEN_TO_ID[k]: i
    for i, k in enumerate(["1", "2", "3", "4", "5", "6", "7", "8", "9", "%10", "%11", "%12"])
}
_BUDGET_SCALES = np.array([25.0, 50.0, 8.0, 12.0, 4.0, 4.0, 8.0, 4.0, 4.0, 2.0], dtype=np.float32)


def tokenize_smiles(smi: str) -> List[int]:
    """Tokenizes a SMILES string greedily using the 64-token chemical vocabulary."""
    ids: List[int] = []
    i = 0
    n = len(smi)
    while i < n:
        matched = False
        for mt in _MULTI_SORTED:
            if smi.startswith(mt, i):
                ids.append(TOKEN_TO_ID[mt])
                i += len(mt)
                matched = True
                break
        if matched:
            continue
        ch = smi[i]
        ids.append(TOKEN_TO_ID.get(ch, UNK_ID))
        i += 1
    return ids


def detokenize_smiles(ids: Sequence[int]) -> str:
    """Converts token IDs back into a SMILES string (stops at EOS, skips PAD/BOS/GEN/EDIT/SEP)."""
    parts: List[str] = []
    for tid in ids:
        t = int(tid)
        if t == EOS_ID:
            break
        if t in (PAD_ID, BOS_ID, GEN_ID, EDIT_ID, SEP_ID, UNK_ID) or t >= VOCAB_SIZE:
            continue
        tok = ID_TO_TOKEN[t]
        if tok.startswith("<RES_"):
            continue
        parts.append(tok)
    return "".join(parts)


def encode_gen_sequence(target_smi: str, max_len: int = MAX_SEQ_LEN) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encodes `<BOS> <GEN> <target_tokens> <EOS> <PAD>...` into `(input_ids, target_ids, loss_mask)`."""
    toks = tokenize_smiles(target_smi)[: max_len - 3]
    seq = [BOS_ID, GEN_ID] + toks + [EOS_ID]
    inp = np.full(max_len, PAD_ID, dtype=np.int32)
    tgt = np.full(max_len, PAD_ID, dtype=np.int32)
    msk = np.zeros(max_len, dtype=np.float32)
    n = len(seq)
    inp[: n - 1] = seq[:-1]
    tgt[: n - 1] = seq[1:]
    # Predict from <GEN> -> first atom through last atom -> <EOS>
    msk[1 : n - 1] = 1.0
    return inp, tgt, msk


def encode_edit_sequence(
    src_smi: str, dst_smi: str, max_len: int = MAX_SEQ_LEN
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encodes `<BOS> <EDIT> <src> <SEP> <dst> <EOS>` with loss masked ONLY onto `<dst> <EOS>`."""
    src_toks = tokenize_smiles(src_smi)
    dst_toks = tokenize_smiles(dst_smi)
    # Reserve space for BOS, EDIT, SEP, EOS and at least dst_toks
    max_src = max(8, max_len - len(dst_toks) - 4)
    src_toks = src_toks[:max_src]
    avail_dst = max_len - len(src_toks) - 4
    dst_toks = dst_toks[: max(1, avail_dst)]

    seq = [BOS_ID, EDIT_ID] + src_toks + [SEP_ID] + dst_toks + [EOS_ID]
    inp = np.full(max_len, PAD_ID, dtype=np.int32)
    tgt = np.full(max_len, PAD_ID, dtype=np.int32)
    msk = np.zeros(max_len, dtype=np.float32)
    n = len(seq)
    inp[: n - 1] = seq[:-1]
    tgt[: n - 1] = seq[1:]
    sep_pos = 2 + len(src_toks)  # index of <SEP> in `inp`
    msk[sep_pos : n - 1] = 1.0
    return inp, tgt, msk


def compute_stoichiometric_state(
    input_ids: Sequence[int],
    target_counts_10: Sequence[int],
    target_rdbe: float,
    is_edit: bool = False,
) -> np.ndarray:
    """
    Computes deterministic `[L, 16]` running stoichiometric & syntax state at every token position `t`.
    For `<EDIT>` sequences, target-atom counting starts after `<SEP>`.
    """
    L = len(input_ids)
    tc = np.asarray(target_counts_10, dtype=np.float32)
    tot_heavy = max(1.0, float(tc[0] + np.sum(tc[2:])))
    state = np.zeros((L, 16), dtype=np.float32)

    emitted = np.zeros(10, dtype=np.float32)
    open_paren = 0
    open_rings = 0
    ring_active = [False] * 12
    dbl_cnt = 0
    trp_cnt = 0
    closed_rings = 0
    in_target = not is_edit

    for t in range(L):
        tid = int(input_ids[t])
        if tid == SEP_ID:
            in_target = True
            emitted[:] = 0.0
            open_paren = 0
            open_rings = 0
            ring_active = [False] * 12
            dbl_cnt = 0
            trp_cnt = 0
            closed_rings = 0
        elif in_target and 0 <= tid < VOCAB_SIZE and tid not in (PAD_ID, BOS_ID, GEN_ID, EDIT_ID, EOS_ID):
            e = int(TOKEN_HEAVY_ELEM[tid])
            if e >= 0:
                emitted[e] += 1.0
            elif tid == _OPEN_PAREN_ID:
                open_paren += 1
            elif tid == _CLOSE_PAREN_ID:
                open_paren = max(0, open_paren - 1)
            elif tid == _DBL_ID:
                dbl_cnt += 1
            elif tid == _TRP_ID:
                trp_cnt += 1
            elif tid in _RING_IDS:
                ri = _RING_IDS[tid]
                if ring_active[ri]:
                    ring_active[ri] = False
                    open_rings = max(0, open_rings - 1)
                    closed_rings += 1
                else:
                    ring_active[ri] = True
                    open_rings += 1

        if in_target:
            rem = tc - emitted
            state[t, :10] = np.clip(rem / _BUDGET_SCALES, -1.5, 4.0)
            rem_heavy = float(max(0.0, rem[0] + np.sum(rem[2:])))
            state[t, 10] = rem_heavy / tot_heavy
            state[t, 11] = min(open_paren, 8) / 8.0
            state[t, 12] = min(open_rings, 6) / 6.0
            rem_rdbe = max(0.0, float(target_rdbe) - float(dbl_cnt + 2 * trp_cnt + closed_rings))
            state[t, 13] = min(rem_rdbe, 30.0) / 15.0
            state[t, 14] = 1.0 if rem_heavy <= 0.5 else 0.0
            state[t, 15] = 1.0 if is_edit else 0.0
        else:
            state[t, :10] = np.clip(tc / _BUDGET_SCALES, -1.5, 4.0)
            state[t, 10] = 1.0
            state[t, 13] = min(max(0.0, float(target_rdbe)), 30.0) / 15.0
            state[t, 15] = 0.0

    return state


def compute_formula_logit_mask(
    emitted_10: Sequence[int],
    target_counts_10: Sequence[int],
    open_branches: int,
    open_rings: int,
) -> np.ndarray:
    """
    Returns boolean mask `[VOCAB_SIZE]` where True = ALLOWED token during Formula-Constrained Beam Search.
    Blocks any heavy-atom token exceeding `target_counts_10`, `<EOS>` until all heavy atoms & brackets/rings
    are closed, and `)` when `open_branches == 0`.
    """
    allow = np.ones(VOCAB_SIZE, dtype=bool)
    allow[PAD_ID] = False
    allow[BOS_ID] = False
    allow[GEN_ID] = False
    allow[EDIT_ID] = False
    allow[SEP_ID] = False
    allow[UNK_ID] = False
    allow[VOCAB_SIZE - 1] = False  # <RES_0>

    rem_heavy = 0
    for tid in range(VOCAB_SIZE):
        e = int(TOKEN_HEAVY_ELEM[tid])
        if e >= 0 and int(emitted_10[e]) >= int(target_counts_10[e]):
            allow[tid] = False
    for e in (0, 2, 3, 4, 5, 6, 7, 8, 9):
        rem_heavy += max(0, int(target_counts_10[e]) - int(emitted_10[e]))

    if rem_heavy > 0 or open_branches > 0 or open_rings > 0:
        allow[EOS_ID] = False
    if open_branches <= 0:
        allow[_CLOSE_PAREN_ID] = False
    return allow
