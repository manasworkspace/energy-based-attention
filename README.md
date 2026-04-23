# Synthetic Dataset Generator
### EBA vs Softmax Attention — Long-Context Benchmark Suite


> Dataset generation code for the paper:
> *"Energy-Based Attention for Uncertainty
Preservation: A Mechanistic Study of
Long-Context Reasoning in Transformers"*
> 

---

## Overview

This repository contains `dataset_generator.py` — the standalone, reproducible generator for all four synthetic benchmark datasets used in the paper. Because the datasets are **procedurally generated** (not stored as static files), this code is the dataset: running it with `--seed 42` reproduces the exact sequences used during training and evaluation.

The generator can be used:
- **as a CLI tool** — inspect samples, export to JSON, print statistics
- **as an importable module** — import the batch functions directly into your own training or evaluation scripts

---

## Requirements

```bash
python >= 3.8    # no external dependencies — stdlib only (random, json, argparse)
```

No `pip install` needed. The generator uses only Python's standard library.

---

## Vocabulary Structure

All four tasks share a single vocabulary of 4,096 tokens, split into **two disjoint ranges**:

| Role | Range | Count | Purpose |
|------|-------|-------|---------|
| KEY tokens | `[10, 1009]` | **1,000** distinct values | Passkeys, needles, facts, targets |
| NOISE tokens | `[1010, 4095]` | **3,086** distinct values | Background / distractor fill |
| QUERY token | `2` | 1 reserved token | Appended to every sequence to trigger recall |

### Why disjoint ranges?

This is a deliberate design choice to prevent shortcut learning:

- If key and noise ranges overlapped, a model could solve every task by learning a simple token-ID threshold filter — no positional attention required.
- With **disjoint** ranges, the model still cannot solve the task by value alone, because it must attend to the **correct position** in the sequence (1,000 possible key values × 4,800 fine-tune examples = memorisation infeasible).
- **Chance-level accuracy = 1/1000 = 0.10%**, so even small improvements are statistically meaningful.

This represents a deliberate hardening over a pilot setup (124 keys, overlapping ranges, 32,000 fine-tune examples) which saturated at 100% accuracy and provided no signal.

---

## Effective Dataset Sizes

Since the dataset is procedurally generated, size is defined by the training budget used in the paper:

| Phase | Formula | Total |
|-------|---------|-------|
| **Pre-training** | `LM_STEPS × LM_BATCH` = 2,000 × 64 | **128,000 sequences** |
| **Fine-tuning** | `BM_STEPS × BM_BATCH` = 100 × 48 | **4,800 sequences per condition** |
| **Evaluation** | `BM_EVAL_B × 32` = 40 × 32 | **1,280 sequences per seed** |

The dataset is **procedurally infinite** — each call generates fresh sequences. The numbers above reflect the exact budget used in the paper experiments.

---

## The Four Benchmark Tasks

### 1. Passkey Retrieval (`passkey`)

A single key token drawn from `[KEY_LO, KEY_HI]` is planted at a fixed fractional position `insert_pct` inside a noise sequence. The model must recall the key value after seeing `QUERY_TOK`.

- **What it tests:** Direct long-range recall from a known position
- **Difficulty axis:** Smaller `insert_pct` (key near start) = longer backward span required
- **Paper conditions:** `seq_len` ∈ {256, 512} × `insert_pct` ∈ {0.05, 0.10, 0.25, 0.50, 0.75} = **10 conditions**

### 2. Needle-in-a-Haystack (`niah`)

A single needle token (from `[KEY_LO, KEY_HI]`) is inserted exactly once into a haystack of noise tokens. The needle is the only token outside the noise range.

- **What it tests:** Selective attention — finding the one anomalous token at an arbitrary depth
- **Note:** Unlike passkey, the model *could* theoretically solve this by detecting the out-of-range token; 1,000 possible needle values makes memorisation infeasible
- **Paper conditions:** `seq_len` ∈ {256, 512} × `needle_pct` ∈ {0.05, 0.10, 0.25, 0.50, 0.75} = **10 conditions**

### 3. Multi-Signal QA (`multi_qa`)

`n_facts` distinct key tokens are planted at evenly-spaced positions throughout a noise sequence. The model must recall the **earliest** fact (position index 0), which requires the longest backward attention span under multi-signal interference.

- **What it tests:** Selective attention under interference — ignoring later signals to recall the first
- **Difficulty axis:** Larger `n_facts` = more interference; recalling fact[0] with 8 concurrent signals is the hardest setting
- **Paper conditions:** `seq_len` ∈ {256, 512} × `n_facts` ∈ {2, 4, 8} = **6 conditions**

### 4. Copy-Recall with Positional Distractors (`copy_recall`)

A target key token is planted at a canonical position `copy_depth`. The **same token** is also planted at 2 additional randomly chosen distractor positions. The model must recall the value from the *correct* position, not just locate the token by value.

- **What it tests:** Positional specificity — attending to the right location when the same token appears multiple times
- **Note:** Because the target appears 3× in the sequence, a purely value-based strategy would be correct by chance ~3× more often — yet position accuracy is what is scored
- **Paper conditions:** `seq_len` ∈ {256, 512} × `copy_depth` ∈ {2%, 5%, 10%, 25%, 50%} of `seq_len` = **10 conditions**

---

## Quickstart

### Inspect samples

```bash
# Passkey: 4 samples, seq_len=256, key inserted at 25% depth
python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 --n 4

# Needle-in-a-Haystack: 3 samples at 10% depth
python dataset_generator.py --task niah --seq_len 512 --needle_pct 0.10 --n 3

# Multi-Signal QA: 2 samples with 4 concurrent facts
python dataset_generator.py --task multi_qa --seq_len 256 --n_facts 4 --n 2

# Multi-Signal QA: hardest setting (8 concurrent facts)
python dataset_generator.py --task multi_qa --seq_len 256 --n_facts 8 --n 2

# Copy-Recall: 3 samples with target at index 25
python dataset_generator.py --task copy_recall --seq_len 256 --copy_depth 25 --n 3
```

### Print vocabulary and dataset statistics

```bash
python dataset_generator.py --info
```

Output includes: vocabulary ranges, chance accuracy, pre-train/fine-tune/eval sizes, and full benchmark condition counts.

### Export samples to JSON

```bash
# Export 1000 passkey samples
python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 \
    --n 1000 --export passkey_samples.json

# Export 100 samples from all four tasks into one JSON
python dataset_generator.py --task all --n 100 --export all_tasks.json
```

Each exported sample has the structure:
```json
{
  "x": [1423, 1887, ..., 512, 2],
  "y": 512,
  "label": "key=512  planted_at_idx=64  found_at_idx=64  seq_len=256"
}
```

### Reproduce paper sequences exactly

```bash
# MASTER_SEED = 42 is the default — this reproduces the paper exactly
python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 --n 10 --seed 42

# Custom seed for ablation
python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 --n 10 --seed 123
```

---

## Import API

```python
from dataset_generator import pk_batch, niah_batch, mqa_batch, cr_batch, lm_batch
import random

random.seed(42)  # reproduce paper sequences

# Passkey Retrieval
x, y = pk_batch(batch_size=32, seq_len=256, insert_pct=0.25)
# x: list of lists [batch_size, seq_len+1], y: list of ints [batch_size]

# Needle-in-a-Haystack
x, y = niah_batch(batch_size=32, seq_len=256, needle_pct=0.10)

# Multi-Signal QA (recall earliest of 4 concurrent facts)
x, y = mqa_batch(batch_size=32, seq_len=256, n_facts=4)

# Copy-Recall with positional distractors
x, y = cr_batch(batch_size=32, seq_len=256, copy_depth=25)

# LM pre-training sequences (next-token prediction)
x, y = lm_batch(batch_size=64, seq_len=256)
# x: [batch_size, seq_len-1], y: [batch_size, seq_len-1] (shifted by 1)
```

---

## Reproducibility

| Parameter | Value | Notes |
|-----------|-------|-------|
| `MASTER_SEED` | **42** | Random seed used in all paper experiments |
| `BM_VOCAB` | 4096 | Total vocabulary size |
| `KEY_LO / KEY_HI` | 10 / 1009 | Key token range (1,000 values) |
| `NOISE_LO / NOISE_HI` | 1010 / 4095 | Noise token range (3,086 values) |
| `QUERY_TOK` | 2 | Recall trigger token |

To reproduce the exact sequences used in the paper, set `random.seed(42)` before calling any batch function, or pass `--seed 42` on the CLI (this is the default).

---

## Benchmark Condition Summary

| Task | Seq-lens | Hyperparameter | Values | Conditions |
|------|----------|---------------|--------|------------|
| Passkey Retrieval | 256, 512 | `insert_pct` | 0.05, 0.10, 0.25, 0.50, 0.75 | 10 |
| Needle-in-a-Haystack | 256, 512 | `needle_pct` | 0.05, 0.10, 0.25, 0.50, 0.75 | 10 |
| Multi-Signal QA | 256, 512 | `n_facts` | 2, 4, 8 | 6 |
| Copy-Recall | 256, 512 | `copy_depth` (% of seq_len) | 2%, 5%, 10%, 25%, 50% | 10 |
| **Total** | | | | **36 conditions** |

Each condition was run with **2 attention modes** (Softmax, EBA) × **2 seeds** = **144 fine-tune runs** total.

---

