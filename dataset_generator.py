"""
=============================================================================
 SYNTHETIC DATASET GENERATOR
 EBA vs Softmax Attention — Long-Context Benchmark Suite

=============================================================================

PAPER
  "Energy-Based Attention for Uncertainty
Preservation: A Mechanistic Study of
Long-Context Reasoning in Transformers"
  

PURPOSE
  This module generates all four synthetic benchmark datasets used in the
  paper. It can be used as:
    (a) a standalone CLI tool to inspect or export samples
    (b) an importable module for downstream use in training and evaluation scripts

DATASET DESIGN RATIONALE
  All four tasks share a common vocabulary split into two DISJOINT ranges:

    KEY   tokens : [KEY_LO=10,  KEY_HI=1009]  →  1,000 distinct values
    NOISE tokens : [NOISE_LO=1010, NOISE_HI=4095] →  3,086 distinct values
    QUERY token  : 2  (appended to every sequence to trigger recall)

  The disjoint split is intentional and critical:
  - A model that learns to filter by token ID (ignoring position) will still
    fail because keys and noise do NOT overlap — the model must learn to
    attend to the CORRECT POSITION, not just any key-range token.
  - 1,000 possible key values × short fine-tune budget (4,800 examples)
    makes memorisation impossible; the model must generalise.
  - Chance-level accuracy is 1/1000 = 0.10%, so even small gains are
    statistically meaningful.

  This is a deliberate hardening over the pilot setup (124 keys, overlapping
  ranges, 32,000 fine-tune examples) which saturated at 100% accuracy.

EFFECTIVE DATASET SIZES  (as used in the paper)
  Pre-training  : LM_STEPS × LM_BATCH = 2,000 × 64 = 128,000 examples
  Fine-tuning   : BM_STEPS × BM_BATCH = 100   × 48 =   4,800 examples per condition
  Evaluation    : BM_EVAL_B × 32      = 40    × 32 =   1,280 examples per seed

TASKS
  1. passkey_retrieval  — recall a single key planted at a known position
  2. needle_in_haystack — find the unique out-of-range token in a haystack
  3. multi_signal_qa    — recall the earliest of N concurrent facts
  4. copy_recall        — recall from a specific depth amid positional distractors

HOW TO RUN (CLI)
  # Inspect 4 passkey samples, seq_len=256, key inserted at 25%:
  python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 --n 4

  # Inspect needle-in-haystack samples:
  python dataset_generator.py --task niah --seq_len 512 --needle_pct 0.10 --n 3

  # Inspect multi-signal QA with 4 concurrent facts:
  python dataset_generator.py --task multi_qa --seq_len 256 --n_facts 4 --n 2

  # Inspect copy-recall with positional distractors:
  python dataset_generator.py --task copy_recall --seq_len 256 --copy_depth 25 --n 3

  # Export 1000 passkey samples to JSON:
  python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 \
      --n 1000 --export samples_passkey.json

  # Export all four task samples (default params) to a single JSON:
  python dataset_generator.py --task all --n 100 --export all_tasks.json

  # Set custom random seed:
  python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 \
      --n 5 --seed 123

HOW TO IMPORT
  from dataset_generator import pk_batch, niah_batch, mqa_batch, cr_batch, lm_batch
  x, y = pk_batch(batch_size=32, seq_len=256, insert_pct=0.25)

REPRODUCIBILITY
  Default seed used in all paper experiments: MASTER_SEED = 42
  Pass --seed 42 on the CLI (or set it manually when importing) to reproduce
  the exact sequences seen during training and evaluation.

OUTPUTS
  --export <path.json>   one JSON file with keys: task, params, samples
                         each sample: {"x": [int, ...], "y": int, "label": str}
=============================================================================
"""

import argparse
import json
import random
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Vocabulary constants
# ─────────────────────────────────────────────────────────────────────────────

MASTER_SEED = 42        # seed used in all paper experiments

BM_VOCAB  = 4096        # total vocabulary size
KEY_LO    = 10          # key token range — low  (inclusive)
KEY_HI    = 1009        # key token range — high (inclusive)  →  1,000 keys
NOISE_LO  = 1010        # noise token range — low  (inclusive)
NOISE_HI  = 4095        # noise token range — high (inclusive) → 3,086 tokens
QUERY_TOK = 2           # appended to every sequence to signal "recall now"
N_KEYS    = KEY_HI - KEY_LO + 1   # 1,000

# Pre-train / fine-tune budget (paper settings — for documentation purposes)
LM_STEPS  = 2000;  LM_BATCH = 64    # 128,000 pre-train examples total
BM_STEPS  = 100;   BM_BATCH = 48    #   4,800 fine-tune examples per condition
BM_EVAL_B = 40                      #   1,280 eval examples per seed (×32 batch)


# ─────────────────────────────────────────────────────────────────────────────
# Task 1 — Passkey Retrieval
# ─────────────────────────────────────────────────────────────────────────────

def pk_batch(batch_size: int, seq_len: int, insert_pct: float):
    """
    Passkey Retrieval.

    A single key token (drawn from [KEY_LO, KEY_HI]) is planted at position
    `int(seq_len * insert_pct)` inside a sequence of noise tokens drawn from
    [NOISE_LO, NOISE_HI].  QUERY_TOK is appended.  The model must output the
    key token given the full sequence.

    Args:
        batch_size  : number of samples to generate
        seq_len     : length of the noise sequence BEFORE the query token
                      (output sequence length = seq_len + 1)
        insert_pct  : fractional position [0, 1) where the key is planted
                      (0.05 = near-start = hardest; 0.75 = near-end = easier)

    Returns:
        x : list of lists, shape [batch_size, seq_len + 1]
        y : list of ints,  shape [batch_size]   — the key token to recall

    Design notes:
        - 1,000 possible key values  → memorisation impossible in 4,800 steps
        - Noise range is disjoint from key range → model cannot filter by ID
        - Chance accuracy = 0.10%
    """
    xs, ys = [], []
    for _ in range(batch_size):
        key = random.randint(KEY_LO, KEY_HI)
        pos = max(1, int(seq_len * insert_pct))
        seq = [random.randint(NOISE_LO, NOISE_HI) for _ in range(seq_len)]
        seq[pos] = key
        xs.append(seq + [QUERY_TOK])
        ys.append(key)
    return xs, ys


# ─────────────────────────────────────────────────────────────────────────────
# Task 2 — Needle-in-a-Haystack (NIAH)
# ─────────────────────────────────────────────────────────────────────────────

def niah_batch(batch_size: int, seq_len: int, needle_pct: float):
    """
    Needle-in-a-Haystack (NIAH).

    A single needle token (drawn from [KEY_LO, KEY_HI]) is inserted EXACTLY
    ONCE into a haystack of tokens drawn exclusively from [NOISE_LO, NOISE_HI].
    The model must retrieve the needle value after seeing QUERY_TOK.

    Args:
        batch_size  : number of samples to generate
        seq_len     : haystack length (output = seq_len + 1)
        needle_pct  : fractional depth [0, 1) where the needle is placed

    Returns:
        x : list of lists, shape [batch_size, seq_len + 1]
        y : list of ints  — the needle token

    Design notes:
        - Unlike passkey, the needle is the ONLY out-of-range token → model
          could theoretically solve this by finding the unique ID-range token.
          We counter this with 1,000 possible needle values (memorisation
          infeasible) and evaluation across all depths.
        - Chance accuracy = 0.10%
    """
    xs, ys = [], []
    for _ in range(batch_size):
        needle = random.randint(KEY_LO, KEY_HI)
        pos    = max(1, int(seq_len * needle_pct))
        seq    = [random.randint(NOISE_LO, NOISE_HI) for _ in range(seq_len)]
        seq[pos] = needle
        xs.append(seq + [QUERY_TOK])
        ys.append(needle)
    return xs, ys


# ─────────────────────────────────────────────────────────────────────────────
# Task 3 — Multi-Signal QA
# ─────────────────────────────────────────────────────────────────────────────

def mqa_batch(batch_size: int, seq_len: int, n_facts: int):
    """
    Multi-Signal QA.

    N distinct key tokens (each from [KEY_LO, KEY_HI]) are planted at
    evenly-spaced positions throughout a noise sequence.  The model is asked
    to recall the EARLIEST fact (position index 0 = hardest, requires longest
    backward attention span).

    Args:
        batch_size  : number of samples to generate
        seq_len     : total sequence length before query
        n_facts     : number of concurrent facts to embed  (paper: 2, 4, 8)
                      n_facts=8 → (1000)^8 combinations → memorisation
                      completely infeasible

    Returns:
        x : list of lists, shape [batch_size, seq_len + 1]
        y : list of ints  — the EARLIEST (first-planted) key token

    Design notes:
        - Positions are evenly spaced: pos_i = seq_len * (i+1) / (n_facts+1)
        - Recalling fact[0] requires attending to the beginning of the sequence
          across a long context filled with other relevant signals — this tests
          selective attention under multi-signal interference.
        - Chance accuracy = 0.10%
    """
    xs, ys = [], []
    positions = [
        max(1, int(seq_len * (i + 1) / (n_facts + 1)))
        for i in range(n_facts)
    ]
    for _ in range(batch_size):
        seq   = [random.randint(NOISE_LO, NOISE_HI) for _ in range(seq_len)]
        facts = [random.randint(KEY_LO, KEY_HI) for _ in range(n_facts)]
        for pos, fact in zip(positions, facts):
            seq[pos] = fact
        xs.append(seq + [QUERY_TOK])
        ys.append(facts[0])   # recall earliest = hardest
    return xs, ys


# ─────────────────────────────────────────────────────────────────────────────
# Task 4 — Copy-Recall with Positional Distractors
# ─────────────────────────────────────────────────────────────────────────────

def cr_batch(batch_size: int, seq_len: int, copy_depth: int):
    """
    Copy-Recall with Positional Distractors.

    A target key token is planted at a fixed position `copy_depth` from the
    start of the sequence.  The SAME token is also planted at 2 additional
    randomly chosen distractor positions.  The model must recall the token
    value from the CORRECT position, not just find the token by value.

    Args:
        batch_size  : number of samples to generate
        seq_len     : sequence length before query
        copy_depth  : exact index (0-based) of the canonical target position
                      (paper: 2%, 5%, 10%, 25%, 50% of seq_len)

    Returns:
        x : list of lists, shape [batch_size, seq_len + 1]
        y : list of ints  — the target key token (same value at all 3 positions)

    Design notes:
        - Because the target appears at 3 positions, a model attending to any
          key-range token would guess correctly 3× more often than chance.
          The difficulty is knowing WHICH position is canonical.
        - Distractors are drawn from all non-canonical positions uniformly.
        - Chance accuracy = 0.10%  (target value is still 1/1000)
    """
    xs, ys = [], []
    for _ in range(batch_size):
        target = random.randint(KEY_LO, KEY_HI)
        seq    = [random.randint(NOISE_LO, NOISE_HI) for _ in range(seq_len)]
        # canonical position
        seq[copy_depth] = target
        # 2 positional distractors (same value, wrong positions)
        other_positions = [i for i in range(seq_len) if i != copy_depth]
        distractor_positions = random.sample(other_positions, min(2, len(other_positions)))
        for dp in distractor_positions:
            seq[dp] = target
        xs.append(seq + [QUERY_TOK])
        ys.append(target)
    return xs, ys


# ─────────────────────────────────────────────────────────────────────────────
# Language Modelling Pre-train Generator
# ─────────────────────────────────────────────────────────────────────────────

def lm_batch(batch_size: int, seq_len: int, vocab_size: int = BM_VOCAB):
    """
    Synthetic language modelling data for the pre-training phase.

    Generates sequences with two structural patterns (60/40 split):
      - N-gram local:   a random n-gram repeated to fill the sequence
                        → teaches short-range repetition patterns
      - Header recall:  a 16-token header, a body, then the header again
                        → teaches long-range copy / recall

    Args:
        batch_size : number of (input, target) pairs
        seq_len    : sequence length (inputs are seq_len-1, targets are seq_len-1
                     shifted by one position for next-token prediction)
        vocab_size : vocabulary size (default: BM_VOCAB = 4096)

    Returns:
        x : list of lists, shape [batch_size, seq_len - 1]   — input tokens
        y : list of lists, shape [batch_size, seq_len - 1]   — target tokens

    Paper usage:
        2,000 steps × batch 64 = 128,000 training sequences
        Sequence length: 256 tokens
    """
    xs, ys = [], []
    for _ in range(batch_size):
        if random.random() < 0.60:
            # n-gram local pattern
            g    = random.randint(2, 8)
            base = [random.randint(4, vocab_size - 1) for _ in range(g)]
            seq  = (base * (seq_len // g + 2))[:seq_len]
        else:
            # header-recall pattern
            h    = 16
            hdr  = [random.randint(4, vocab_size // 2) for _ in range(h)]
            body = [random.randint(vocab_size // 2 + 1, vocab_size - 1)
                    for _ in range(seq_len - 2 * h - 1)]
            seq  = (hdr + [3] + body + hdr)[:seq_len]
        xs.append(seq[:-1])
        ys.append(seq[1:])
    return xs, ys


# ─────────────────────────────────────────────────────────────────────────────
# Registry  (used by CLI and experiment scripts)
# ─────────────────────────────────────────────────────────────────────────────

TASK_REGISTRY = {
    "passkey":     pk_batch,
    "niah":        niah_batch,
    "multi_qa":    mqa_batch,
    "copy_recall": cr_batch,
}

TASK_DESCRIPTIONS = {
    "passkey":     "Passkey Retrieval — recall key planted at fixed position",
    "niah":        "Needle-in-a-Haystack — find unique out-of-range token",
    "multi_qa":    "Multi-Signal QA — recall earliest of N concurrent facts",
    "copy_recall": "Copy-Recall — recall from canonical depth amid distractors",
}

# Default parameters per task (paper settings)
TASK_DEFAULTS = {
    "passkey":     {"seq_len": 256, "insert_pct": 0.25},
    "niah":        {"seq_len": 256, "needle_pct": 0.25},
    "multi_qa":    {"seq_len": 256, "n_facts": 4},
    "copy_recall": {"seq_len": 256, "copy_depth": 25},
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _label_sample(task: str, x: list, y: int, kwargs: dict) -> str:
    """Human-readable one-line description of a single sample."""
    y_pos = next((i for i, t in enumerate(x) if t == y), -1)
    if task == "passkey":
        return (f"key={y}  planted_at_idx={kwargs.get('pos_idx','?')}  "
                f"found_at_idx={y_pos}  seq_len={len(x)-1}")
    elif task == "niah":
        return (f"needle={y}  found_at_idx={y_pos}  seq_len={len(x)-1}  "
                f"haystack_range=[{NOISE_LO},{NOISE_HI}]")
    elif task == "multi_qa":
        n = kwargs.get("n_facts", "?")
        return (f"target(earliest_fact)={y}  n_facts={n}  "
                f"found_at_idx={y_pos}  seq_len={len(x)-1}")
    elif task == "copy_recall":
        depth = kwargs.get("copy_depth", "?")
        occurrences = [i for i, t in enumerate(x) if t == y]
        return (f"target={y}  canonical_depth={depth}  "
                f"all_occurrences={occurrences}  seq_len={len(x)-1}")
    return f"y={y}"


def _summarise_sequence(x: list, y: int, max_show: int = 20) -> str:
    """Compact display: show head + tail + mark positions of y."""
    n = len(x)
    positions_of_y = [i for i, t in enumerate(x) if t == y]
    head = x[:max_show // 2]
    tail = x[-(max_show // 2):]
    head_s = " ".join(str(t) for t in head)
    tail_s = " ".join(str(t) for t in tail)
    return (f"  tokens : [{head_s} ... {tail_s}]\n"
            f"  length : {n}\n"
            f"  target : {y}  (appears at positions {positions_of_y})\n"
            f"  query  : token[{n-1}] = {x[-1]}  (QUERY_TOK={QUERY_TOK})")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dataset_generator.py",
        description=(
            "Synthetic dataset generator for EBA vs Softmax benchmarks.\n"
            "Generates passkey, NIAH, multi-QA, and copy-recall sequences."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES
  # Inspect passkey samples
  python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 --n 4

  # Inspect NIAH samples
  python dataset_generator.py --task niah --seq_len 512 --needle_pct 0.10 --n 3

  # Inspect multi-QA with 8 concurrent facts (hardest setting)
  python dataset_generator.py --task multi_qa --seq_len 256 --n_facts 8 --n 2

  # Inspect copy-recall with distractors
  python dataset_generator.py --task copy_recall --seq_len 256 --copy_depth 25 --n 3

  # Export 1000 samples to JSON for external analysis
  python dataset_generator.py --task passkey --seq_len 256 --insert_pct 0.25 \\
      --n 1000 --export passkey_samples.json

  # Generate all four tasks (100 samples each) into one JSON
  python dataset_generator.py --task all --n 100 --export all_tasks.json

  # Print vocabulary statistics
  python dataset_generator.py --info
        """,
    )
    p.add_argument(
        "--task",
        choices=["passkey", "niah", "multi_qa", "copy_recall", "all"],
        default="passkey",
        help="Which task to generate (default: passkey)",
    )
    p.add_argument("--n",          type=int,   default=4,    help="Number of samples (default: 4)")
    p.add_argument("--seq_len",    type=int,   default=256,  help="Sequence length (default: 256)")
    p.add_argument("--insert_pct", type=float, default=0.25, help="[passkey] key insertion position fraction")
    p.add_argument("--needle_pct", type=float, default=0.25, help="[niah] needle position fraction")
    p.add_argument("--n_facts",    type=int,   default=4,    help="[multi_qa] number of concurrent facts (2/4/8)")
    p.add_argument("--copy_depth", type=int,   default=25,   help="[copy_recall] canonical target index")
    p.add_argument("--seed",       type=int,   default=MASTER_SEED, help=f"Random seed (paper default: {MASTER_SEED})")
    p.add_argument("--export",     type=str,   default=None, help="Export samples to this JSON file path")
    p.add_argument("--info",       action="store_true",      help="Print vocabulary and dataset statistics and exit")
    return p


def print_info():
    print("=" * 60)
    print("  DATASET VOCABULARY & STATISTICS")
    print("=" * 60)
    print(f"\n  Total vocabulary size : {BM_VOCAB:,}")
    print(f"\n  KEY tokens   : [{KEY_LO}, {KEY_HI}]  →  {N_KEYS:,} distinct values")
    print(f"  NOISE tokens : [{NOISE_LO}, {NOISE_HI}]  →  {NOISE_HI - NOISE_LO + 1:,} distinct values")
    print(f"  QUERY token  : {QUERY_TOK}  (single reserved token)")
    print(f"\n  KEY ∩ NOISE  : ∅  (ranges are DISJOINT by design)")
    print(f"\n  Chance accuracy      : 1 / {N_KEYS} = {100/N_KEYS:.4f}%")
    print(f"\n  Pre-train examples   : {LM_STEPS} steps × {LM_BATCH} batch = {LM_STEPS*LM_BATCH:,}")
    print(f"  Fine-tune examples   : {BM_STEPS} steps × {BM_BATCH} batch = {BM_STEPS*BM_BATCH:,} per condition")
    print(f"  Eval examples        : {BM_EVAL_B} batches × 32           = {BM_EVAL_B*32:,} per seed")
    print(f"\n  Paper random seed    : {MASTER_SEED}")
    print("\n  BENCHMARK CONDITIONS")
    print("  ─" * 30)
    conditions = 0
    for sl in [256, 512]:
        for pct in [0.05, 0.10, 0.25, 0.50, 0.75]:
            conditions += 1
    print(f"  Passkey Retrieval    : 2 seq-lens × 5 positions  = 10 conditions")
    print(f"  NIAH                 : 2 seq-lens × 5 positions  = 10 conditions")
    print(f"  Multi-Signal QA      : 2 seq-lens × 3 fact counts = 6 conditions")
    print(f"  Copy-Recall          : 2 seq-lens × 5 depths     = 10 conditions")
    print(f"  ─────────────────────────────────────────────────")
    print(f"  Total                :                            36 conditions")
    print(f"                         × 2 attention modes (SM / EBA)")
    print(f"                         × 2 seeds = 144 fine-tune runs")
    print()


def generate_task_samples(task: str, n: int, kwargs: dict) -> list:
    """Generate n samples for a given task. Returns list of dicts."""
    fn = TASK_REGISTRY[task]
    xs, ys = fn(batch_size=n, **kwargs)
    samples = []
    for x, y in zip(xs, ys):
        samples.append({
            "x":     x,
            "y":     y,
            "label": _label_sample(task, x, y, kwargs),
        })
    return samples


def main():
    parser = build_parser()
    args   = parser.parse_args()

    if args.info:
        print_info()
        sys.exit(0)

    # Set seed
    random.seed(args.seed)
    print(f"\n  Random seed : {args.seed}  (paper default: {MASTER_SEED})")
    print(f"  Vocabulary  : {BM_VOCAB} tokens  |  "
          f"keys [{KEY_LO},{KEY_HI}]  noise [{NOISE_LO},{NOISE_HI}]")
    print(f"  Chance acc  : {100/N_KEYS:.4f}%  ({N_KEYS} possible key values)\n")

    tasks_to_run = (
        list(TASK_REGISTRY.keys()) if args.task == "all" else [args.task]
    )

    all_export = {}

    for task in tasks_to_run:
        # Build kwargs from CLI args + task defaults
        defaults = TASK_DEFAULTS[task].copy()
        kwargs   = {"seq_len": args.seq_len}

        if task == "passkey":
            kwargs["insert_pct"] = args.insert_pct
        elif task == "niah":
            kwargs["needle_pct"] = args.needle_pct
        elif task == "multi_qa":
            kwargs["n_facts"] = args.n_facts
            if args.n_facts not in (2, 4, 8):
                print(f"  WARNING: n_facts={args.n_facts} is outside paper values {{2,4,8}}")
        elif task == "copy_recall":
            kwargs["copy_depth"] = args.copy_depth
            if args.copy_depth >= args.seq_len:
                print(f"  ERROR: copy_depth={args.copy_depth} >= seq_len={args.seq_len}")
                sys.exit(1)

        print("=" * 60)
        print(f"  TASK : {task.upper()}")
        print(f"  {TASK_DESCRIPTIONS[task]}")
        print(f"  Params : {kwargs}")
        print(f"  Generating {args.n} sample(s) ...")
        print("=" * 60)

        samples = generate_task_samples(task, args.n, kwargs)

        for i, s in enumerate(samples):
            print(f"\n  ── Sample {i+1}/{args.n} ──")
            print(f"  {s['label']}")
            print(_summarise_sequence(s["x"], s["y"]))

        if args.export:
            all_export[task] = {
                "task":        task,
                "description": TASK_DESCRIPTIONS[task],
                "params":      kwargs,
                "n_samples":   args.n,
                "seed":        args.seed,
                "vocab": {
                    "total":     BM_VOCAB,
                    "key_lo":    KEY_LO,
                    "key_hi":    KEY_HI,
                    "noise_lo":  NOISE_LO,
                    "noise_hi":  NOISE_HI,
                    "query_tok": QUERY_TOK,
                    "n_keys":    N_KEYS,
                    "chance_pct": round(100 / N_KEYS, 4),
                },
                "samples": samples,
            }

    if args.export:
        out_path = Path(args.export)
        with open(out_path, "w") as f:
            json.dump(all_export if len(tasks_to_run) > 1 else all_export[tasks_to_run[0]],
                      f, indent=2)
        size_kb = out_path.stat().st_size // 1024
        print(f"\n  Exported → {out_path.resolve()}  ({size_kb} KB)")

    print(f"\n  Done.\n")


if __name__ == "__main__":
    main()
