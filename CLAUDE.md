# Are LLMs Price Sensitive?

Binary conjoint choice experiment testing whether small open-source LLMs
exhibit price sensitivity when choosing between hotel room options.

## Environment

- **Python**: Use the `datasci` conda environment.
  Executable: `/c/Users/pak_o/anaconda3/envs/datasci/python.exe`
  (conda cannot be activated directly in this shell; call the executable by path)
- **Key packages**: numpy, pandas, statsmodels, matplotlib
- **Platform**: Windows (MINGW64/Git Bash)
- **Ollama**: LLM inference runs locally via Ollama (must be running for `run_conjoint_llm.py`)

## Project structure

### Shared configuration
- `config.py` -- **single source of truth** for the LLM registry (`MODELS` dict),
  attribute encoding (`BED_RANK`), and shared data-loading helpers. All estimation
  and plotting scripts import from here. To add a new model, only edit this file.

### Data generation
- `generate_conjoint_tasks.py` -- creates `conjoint_tasks.csv` (3,600 binary choice tasks)
- `run_conjoint_llm.py` -- scores tasks via Ollama LLMs, produces result CSVs
- `DATA_README.txt` -- full documentation of the experimental design and data files

### Data files
- `conjoint_tasks.csv` -- task definitions (3,600 rows: task_id, a/b attributes)
- `conjoint_results_{model}[_swap].csv` -- LLM choices (task_id, choice, raw_output)
  - Each LLM has original + swap ordering (7,200 obs per LLM)
  - Swap files have task_id offset +1000; subtract 1000 to align with tasks

### Estimation scripts (`estimation/`)
- `estimation/parametric.py` -- parametric logit (log-price and linear price specs)
  - Output: `estimate_logit_results.txt`
- `estimation/nonparametric.py` -- non-parametric logit (price decile dummies)
  - Outputs: `estimate_logit_nonparametric_results.txt`, `nonparametric_decile_coefficients.csv`

### Plotting scripts (`plots/`)
- `plots/decile_coefficients.py` -- decile coefficients by LLM with +/-1 SE bands
  - Reads: `nonparametric_decile_coefficients.csv` (run `estimation/nonparametric.py` first)
  - Output: `decile_coefficients_plot.png`
- `plots/parametric_vs_nonparametric.py` -- overlay parametric vs non-parametric curves (1 x N grid)
  - Output: `parametric_vs_nonparametric.png`
- `plots/by_star_tier.py` -- same comparison split by 2-3 star vs 4-5 star hotels (2 x N grid)
  - Output: `parametric_vs_nonparametric_by_stars.png`
- `plots/by_room_size.py` -- same comparison split by small vs large rooms (2 x N grid)
  - Output: `parametric_vs_nonparametric_by_room_size.png`
- `plots/hero.py` -- polished dark-theme plot for social media (3 models only)
  - Output: `linkedin_price_sensitivity.png`

## How to add a new LLM

1. **Score it**: run `run_conjoint_llm.py` twice (original + swap):
   ```
   python run_conjoint_llm.py --model <ollama_model_name>
   python run_conjoint_llm.py --model <ollama_model_name> --swap
   ```
   This produces two CSVs: `conjoint_results_{tag}.csv` and `conjoint_results_{tag}_swap.csv`.

2. **Register it**: add one entry to the `MODELS` dict in `config.py`:
   ```python
   'Display Name': ('conjoint_results_{tag}.csv',
                     'conjoint_results_{tag}_swap.csv'),
   ```
   That's it. All estimation and plotting scripts import from `config.py` and will
   automatically pick up the new model. Plot layouts adapt to the number of models
   (columns scale with `len(MODELS)`).

3. **Re-run** the estimation and plot scripts to regenerate outputs.

## How to vary prompts

The prompt template lives in `run_conjoint_llm.py` as `PROMPT_TEMPLATE`. To test
a prompt variant:

1. Edit the template in `run_conjoint_llm.py`, or create a copy of the script
   with the alternate prompt.
2. Use the `--tag` flag to distinguish output files:
   ```
   python run_conjoint_llm.py --model gemma3:latest --tag prompt_v2
   python run_conjoint_llm.py --model gemma3:latest --tag prompt_v2 --swap
   ```
   This produces `conjoint_results_gemma3_latest_prompt_v2.csv` (and `_swap.csv`).
3. Register the variant as a separate entry in `config.py`:
   ```python
   'Gemma3 4B (v2 prompt)': ('conjoint_results_gemma3_latest_prompt_v2.csv',
                              'conjoint_results_gemma3_latest_prompt_v2_swap.csv'),
   ```

## How to add new conjoint task types

The current design is a hotel room binary choice. To add a new product category
or attribute structure:

1. Create a new task generation script (modeled on `generate_conjoint_tasks.py`)
   that outputs a CSV with the same column structure: `task_id`, `a_*`, `b_*` attributes.
2. Set `TASKS_FILE` in `config.py` to point to the new task file (or parameterize it).
3. If attributes change (e.g., no more bed type, new attributes added), update:
   - `BED_RANK` or equivalent encoding in `config.py`
   - `build_dataset()` in `config.py` to construct the appropriate difference variables
   - The controls list in each estimation/plot script
4. The prompt template in `run_conjoint_llm.py` must match the new attributes.

## Dataset construction (shared via config.py)

All scripts use `config.build_dataset(model_name, decile_edges=None)` which:
1. Concatenates original + swap result CSVs (subtracts 1000 from swap task_ids)
2. Merges with `conjoint_tasks.csv` on task_id
3. Constructs difference variables:
   - `choice_A = 1{choice == "A"}` (dependent variable)
   - `d_price = a_price - b_price`
   - `d_log_price = ln(a_price) - ln(b_price)` (natural log)
   - `d_sqft_100 = (a_sqft - b_sqft) / 100`
   - `d_bed = rank(a_bed) - rank(b_bed)` (single=0, double=1, queen=2, king=3)
   - `d_stars = a_stars - b_stars`
4. If `decile_edges` is passed, adds difference-coded decile dummies (dd_D2..dd_D10)

## Running scripts

All scripts run from the project root:
```
/c/Users/pak_o/anaconda3/envs/datasci/python.exe <script.py>
```

Dependency order:
- `estimation/nonparametric.py` must run before `plots/decile_coefficients.py`
  and `plots/hero.py` (produces the CSV they read)
- All other scripts are self-contained

## Conventions

- Text output uses UTF-8 encoding (pass `encoding='utf-8'` when writing)
- ASCII-only characters in formatted output (no Unicode box-drawing -- breaks cp1252 console)
- Plots save at 200 DPI as PNG
- File naming: `conjoint_results_{model_tag}[_{extra_tag}][_swap].csv`
