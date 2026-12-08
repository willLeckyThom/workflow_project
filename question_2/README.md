# Question 2 – Sustainability (SCI for AI)

This folder computes the Software Carbon Intensity (SCI) of the baseline classifier of Question 1, following the Green Software Foundation's SCI for AI specification:
- a Provider score (training) and a Consumer score (inference);
- carbon-aware simulations: time-shifting, location-shifting, deadline-aware scheduling and lifespan sensitivity.

## Environment

The code reuses the Python environment of **Practice 7 (SCI for AI)**, the only lab environment that contains CodeCarbon. Its `pyproject.toml` lists the libraries (CodeCarbon, scikit-learn, pandas, NumPy, Matplotlib, PyYAML), and its `uv.lock` freezes their exact versions, so everyone gets the same versions as the lab.

Tested on Linux (WSL2 on Windows 11) with a Lenovo ThinkPad X1 Carbon Gen 12 (Intel Core Ultra 5 125H).

Put these files in the same folder:

```
pyproject.toml   uv.lock          (from Practice 7)
main.py  config.py  classifier.py  measure.py  sci.py  simulate.py  report.py
```

## How to run

```bash
# 1. Install the uv package manager (once), then reload the shell
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv --version

# 2. Create the virtual environment with the locked versions (once)
uv sync

# 3. Run the whole pipeline (about 20 s), from this folder
uv run python main.py
```

If the UCI server is unavailable, use a local copy of the dataset:

```bash
ADULT_PATH=adult.data uv run python main.py
```

### Optional: verify with the GSF Impact Framework

This step needs a recent Node.js, for example installed with `nvm`.

```bash
npm install -g @grnsft/if
if-run -m q2_outputs/q2_sci_manifest.yml -o q2_outputs/q2_sci_manifest_out
```

The output give the same O, M and SCI values as the Python code.

## Files

| File | Role |
|---|---|
| `config.py` | All numbers and assumptions: measurement settings (100 loops, 50 ms sampling, country `BEL`), hardware profiles (TE, lifespan, RR/ToR, PUE), hourly grid profiles of 15/05/2025, scenarios |
| `classifier.py` | Rebuilds the classifier of Q1: same data, binarised age, 60/20/20 split with `random_state=42` |
| `measure.py` | Measures the energy E and the duration with CodeCarbon: one warm-up, then 100 loops in a single measurement |
| `sci.py` | One function per term: O, M, SCI, R, crossover |
| `simulate.py` | Time shift, location shift, deadline scheduler, lifespan sensitivity |
| `report.py` | Writes the CSV tables, the Impact Framework manifest and the figure |
| `main.py` | Runs everything in order and prints the results |

To change an assumption, such as the lifespan, the TE of the laptop or the resource share of a server, edit `config.py` only.

## Outputs (`q2_outputs/`)

| File | Content |
|---|---|
| `q2_sci_scores.csv` | Provider, Provider + validation, and Consumer scores (E, TiR, O, M, SCI) |
| `q2_time_shift.csv` | SCI at each hour of the day for the 6 grids |
| `q2_location_shift.csv` | Laptop on 6 grids and cloud VM in 3 regions |
| `q2_deadline_scheduler.csv` | SCI reduction for each maximum accepted delay |
| `q2_lifespan_sensitivity.csv` | SCI for a laptop lifespan of 4, 6, 8 and 10 years |
| `q2_sci_manifest.yml` | Impact Framework manifest with 23 scenarios |
| `q2_figures.png` | Figures A (time shift), B (location shift) and C (deadline) |

The absolute values change slightly from run to run (about 20 %, because of the laptop's background activity). The percentages and conclusions do not change.