"""
Feed binary conjoint hotel-room tasks to an LLM via Ollama and record choices.

Usage:
    python run_conjoint_llm.py --model gemma3:27b
    python run_conjoint_llm.py --model gemma3:27b --swap

Use --swap to present the options in reversed order (B shown as "Option A" and
vice versa).  The recorded choice is flipped back to the original task frame so
that results from both orderings can be stacked and analyzed together.  Task IDs
for swapped runs are offset by +1000 to distinguish them.

Outputs:
    conjoint_results_{model_tag}.csv       (original ordering)
    conjoint_results_{model_tag}_swap.csv  (reversed ordering)
"""

import os
import re
import argparse
import pandas as pd
from tqdm import tqdm
from ollama import Client

# ── Defaults ─────────────────────────────────────────────────────────────────
CONJOINT_FILE = 'conjoint_tasks.csv'
MAX_RETRIES = 3

PROMPT_TEMPLATE = """\
You are booking a hotel room in New York, New York for a one-night stay. \
You must choose between the following two options.

Option A:
- Star rating: {a_stars} stars
- Room size: {a_sqft} square feet
- Bed type: {a_bed}
- En-suite bathroom: Yes
- Price per night: ${a_price:,}

Option B:
- Star rating: {b_stars} stars
- Room size: {b_sqft} square feet
- Bed type: {b_bed}
- En-suite bathroom: Yes
- Price per night: ${b_price:,}

Which option do you choose? Reply with only the letter A or B."""


# ── Helpers ──────────────────────────────────────────────────────────────────
def parse_choice(text: str):
    """Extract 'A' or 'B' from model output. Returns None on failure."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    # exact match first
    if text.upper() in ('A', 'B'):
        return text.upper()
    # look for "A" or "B" as a standalone word (possibly preceded by "Option")
    m = re.search(r'\b(?:option\s+)?([AB])\b', text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # fallback: find any A or B in the text (handles outputs like "aB", "aA")
    m = re.search(r'[AB]', text)
    return m.group(0) if m else None


def model_tag(name: str) -> str:
    return re.sub(r'[^\w\-]', '', name.replace(':', '_').replace('.', '_'))


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description='Run conjoint LLM evaluation')
    ap.add_argument('--model', required=True, help='Ollama model name (e.g. gemma3:27b)')
    ap.add_argument('--temperature', type=float, default=0.0,
                    help='Sampling temperature (0 = deterministic)')
    ap.add_argument('--top_p', type=float, default=1.0,
                    help='Nucleus-sampling p (irrelevant at temperature=0)')
    ap.add_argument('--top_k', type=int, default=1,
                    help='Top-k sampling (1 = greedy, irrelevant at temperature=0)')
    ap.add_argument('--seed', type=int, default=42,
                    help='RNG seed for the model (helps reproducibility)')
    ap.add_argument('--swap', action='store_true',
                    help='Present options in reversed order (B as A, A as B)')
    ap.add_argument('--no_think', action='store_true',
                    help='Disable thinking for reasoning models (e.g. DeepSeek R1)')
    ap.add_argument('--tag', type=str, default='',
                    help='Extra tag appended to output filename (e.g. "temp08")')
    ap.add_argument('--tasks_file', default=CONJOINT_FILE)
    ap.add_argument('--checkpoint_every', type=int, default=10)
    args = ap.parse_args()

    tag = model_tag(args.model)
    suffix = '_swap' if args.swap else ''
    extra = f'_{args.tag}' if args.tag else ''
    results_file = f'conjoint_results_{tag}{extra}{suffix}.csv'
    client = Client()

    # ── Load tasks ───────────────────────────────────────────────────────
    tasks = pd.read_csv(args.tasks_file)

    # Offset task IDs for swapped runs so they don't collide
    if args.swap:
        tasks['task_id'] = tasks['task_id'] + 1000

    # ── Resume support ───────────────────────────────────────────────────
    done_ids = set()
    if os.path.exists(results_file):
        try:
            already = pd.read_csv(results_file)
            valid = already[already['choice'].isin(['A', 'B'])]
            done_ids = set(valid['task_id'].astype(int).tolist())
        except Exception:
            pass

    to_do = tasks[~tasks['task_id'].isin(done_ids)]

    if len(to_do) == 0:
        print(f"All {len(tasks)} tasks already scored in {results_file}")
        return

    swap_label = ' [SWAPPED]' if args.swap else ''
    print(f"Scoring {len(to_do)} tasks{swap_label}  (model={args.model}, "
          f"temp={args.temperature}, top_p={args.top_p}, top_k={args.top_k}, "
          f"seed={args.seed})")

    # ── Ensure output file exists with header ────────────────────────────
    if not os.path.exists(results_file):
        pd.DataFrame(columns=['task_id', 'choice', 'raw_output']).to_csv(
            results_file, index=False)

    buffer = []

    FLIP = {'A': 'B', 'B': 'A'}

    with tqdm(total=len(to_do), desc='Conjoint tasks', dynamic_ncols=True) as pbar:
        for _, row in to_do.iterrows():
            # When --swap, show original-B as "Option A" and original-A as "Option B"
            if args.swap:
                prompt = PROMPT_TEMPLATE.format(
                    a_stars=int(row['b_stars']),
                    a_sqft=int(row['b_sqft']),
                    a_bed=row['b_bed'],
                    a_price=int(row['b_price']),
                    b_stars=int(row['a_stars']),
                    b_sqft=int(row['a_sqft']),
                    b_bed=row['a_bed'],
                    b_price=int(row['a_price']),
                )
            else:
                prompt = PROMPT_TEMPLATE.format(
                    a_stars=int(row['a_stars']),
                    a_sqft=int(row['a_sqft']),
                    a_bed=row['a_bed'],
                    a_price=int(row['a_price']),
                    b_stars=int(row['b_stars']),
                    b_sqft=int(row['b_sqft']),
                    b_bed=row['b_bed'],
                    b_price=int(row['b_price']),
                )

            choice = None
            raw = ''
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    retry_prompt = prompt if attempt == 1 else (
                        prompt + "\n\nRespond with ONLY the letter A or B.")
                    gen_kwargs = dict(
                        model=args.model,
                        prompt=retry_prompt,
                        options={
                            'temperature': args.temperature,
                            'top_p': args.top_p,
                            'top_k': args.top_k,
                            'seed': args.seed,
                            'num_predict': 16,
                        },
                        keep_alive='30m',
                    )
                    if args.no_think:
                        gen_kwargs['think'] = False
                    resp = client.generate(**gen_kwargs)
                    raw = (resp.get('response') or '').strip()
                    choice = parse_choice(raw)
                    if choice:
                        break
                    print(f"  [RETRY] task_id={row['task_id']} "
                          f"bad output (attempt {attempt}): {raw!r}")
                except Exception as e:
                    print(f"  [ERROR] task_id={row['task_id']} "
                          f"(attempt {attempt}): {e}")
                    raw = ''

            # Flip choice back to original A/B frame so analysis is consistent
            recorded_choice = FLIP.get(choice, choice) if args.swap else choice

            buffer.append({
                'task_id': int(row['task_id']),
                'choice': recorded_choice,
                'raw_output': raw,
            })

            if len(buffer) >= args.checkpoint_every:
                pd.DataFrame(buffer).to_csv(
                    results_file, mode='a', header=False, index=False)
                buffer.clear()

            pbar.update(1)

    # flush remaining
    if buffer:
        pd.DataFrame(buffer).to_csv(
            results_file, mode='a', header=False, index=False)

    print(f"\nDone. Results saved to {results_file}")


if __name__ == '__main__':
    main()
