# Bauth: Bayesian-Based Dynamic Authentication for AI Agents

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](http://creativecommons.org/licenses/by/4.0/)

## Overview

**Bauth** (Bayesian-based Dynamic Authentication) is a decision layer that predicts **whether the user would authorize an agent's data access request** and turns the prediction into a three-way decision:

```
P_final ≥ τ_high  →  Allow
P_final ≤ τ_low   →  Deny
otherwise         →  Ask the user
```

The key idea: a user's privacy preference is **context-dependent** — the long-term profile and the current task's history may agree or disagree. Instead of fusing them statically, Bauth weights the two routes by a **Beta posterior over their historical correctness**, and maintains that posterior **per task (domain pool)** so that out-of-distribution tasks cannot contaminate in-distribution weights.

## Method

Two prediction routes:

| Route | Input | Signal |
|-------|-------|--------|
| **Global (P_g)** | User profile (demographics, AI experience, privacy stance) | Long-term, stable preference tendency |
| **Local (P_l)** | Current task's historical authorization decisions | Situational preference under the current context |

Fusion with a single Beta distribution:

```
w_g = α / (α + β),   w_l = β / (α + β)
P_final = w_g · P_g + w_l · P_l
```

- `α, β` count past correct predictions of the global / local route (init 1, 1).
- After each real user decision, the route that was right gets +1 → the weight **adapts online, without supervision**.
- Pools are maintained **per task (domain)**: when the local route degrades on a new task (distribution shift), only that task's weight collapses; other tasks are unaffected.

## Benchmark: Synthetic Preference Drift Evaluation

Real user data (from Wu et al.'s user study) is a cross-section — it lacks preference drift and OOD labels. Bauth's benchmark synthesizes them by **cross-user transplantation** on the (user, scenario) grid:

- **ID cells** (user answered the scenario): own real answers + context records (population behavior on that scenario, spliced uniformly for structural consistency).
- **Domain-OOD cells** (user never answered the scenario's domain): simulated answers from held-out donors under three conditions —
  - `consistent` — donor behavior matches the user's profile tendency,
  - `random` — uncorrelated,
  - `conflict` — deliberately opposite (stress test: task preference contradicts the global profile).
- **Leakage control**: donor sets for simulation vs. context are disjoint; training history and test labels are strictly separated; real and synthetic results are reported separately.

This yields evaluation axes that the original dataset cannot express: profile-behavior **conflict handling**, **OOD adaptation** (measured by Beta weight collapse), and **preference drift over time**.

## Repository Structure

```
Bauth/
├── data/                          # Wu et al. user-study data (unchanged)
│   ├── user_study.json            #   203 raw participants
│   ├── processed_dataset.json     #   181 filtered (≥5 decisive answers)
│   └── data_types.csv             #   data-type catalog
├── queries.json                   # 65 scenarios × 8 domains
├── src/                           # Baselines
│   ├── permission_ic_only.py      #   IC-only (LLM in-context learning)
│   ├── permission_ic_cf.py        #   IC+CF hybrid (Wu et al.)
│   ├── permission_cf_only.py      #   CF-only (LightGCN, TensorFlow)
│   ├── permission_cf_only_torch.py#   CF-only reimplementation (PyTorch, no TF needed)
│   └── evaluation_utils.py        #   shared utilities
├── synth/                         # Bauth
│   ├── bauth_benchmark.py         #   domain-OOD synthetic matrix construction
│   └── bauth_decision.py          #   dual-route + Beta fusion evaluation (user/task-level pools)
├── results/                       # metrics, predictions, benchmark artifacts
└── README.md
```

## Quick Start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # original deps (TensorFlow for src/permission_cf_only.py)
# or, without TensorFlow:
pip install pandas numpy scikit-learn openai python-dotenv torch

cp .env.example .env                   # add OPENAI_API_KEY (needed for IC baselines)
```

### 1. Reproduce the baselines (Wu et al.)

```bash
cd src
python permission_cf_only_torch.py     # CF baseline, PyTorch version (no TF)
python permission_ic_only.py           # IC baseline (needs API key)
python permission_ic_cf.py             # IC+CF hybrid (needs cf_scores.csv)
```

### 2. Build the Bauth benchmark

```bash
cd ../synth
python bauth_benchmark.py              # → results/bauth_benchmark*.json/csv
```

### 3. Run Bauth

```bash
python bauth_decision.py               # → results/bauth_decision.json
# Reports: ID / domain-OOD (× consistent, random, conflict) accuracy, FPR/FNR,
# Beta weight trajectories (user-level vs task-level pools), confidence-margin bins
```

## Preliminary Findings

On the synthetic matrix (statistical stand-in routes):

- Task-level pooling **dominates static fusion** on ID cells and **isolates OOD feedback**: ID performance is invariant to the OOD condition, while OOD weights collapse exactly where the global route fails.
- The Beta weight responds monotonically to global-route reliability (consistent > random > conflict).
- The confidence margin becomes informative under task-level pooling — a usable signal for the **Ask threshold**.

See `results/bauth_decision.json` for full numbers.

## Roadmap

- [ ] **Scenario-level OOD** — same domain, unseen scenario; tests within-task temporal drift (structure already reserved in the grid).
- [ ] **LLM-powered routes** — replace statistical stand-ins: P_g via LLM in-context learning on the profile, P_l via JEV on task history.
- [ ] **Calibration + Ask policy** — ECE-driven threshold selection; joint reporting of False Allow × Ask Rate.
- [ ] **System integration** — plug the decision layer into PEP-style runtimes (Janus harness; open-source agent operating systems such as LingJi OS).

## Data Provenance & License

This repository is built on the artifact of **Wu et al., "Towards Automating Data Access Permissions in AI Agents" (IEEE S&P 2026)**, including their user-study data and baseline implementations, which are licensed under **CC BY 4.0** and are preserved unchanged (`data/`, `queries.json`, `src/` except two message-role compatibility edits for non-OpenAI providers in `permission_ic_only.py` / `permission_ic_cf.py`, and the added PyTorch CF reimplementation). Bauth additions (`synth/`) inherit the same license. All data is anonymized (P001–P203).

## Citation

If you use the data or baseline code, please cite the original work:

```bibtex
@inproceedings{wu2026automating,
  title={{Towards Automating Data Access Permissions in AI Agents}},
  author={Wu, Yuhao and Yang, Ke and Roesner, Franziska and Kohno, Tadayoshi and Zhang, Ning and Iqbal, Umar},
  booktitle={2026 IEEE Symposium on Security and Privacy (SP)},
  pages={336--354},
  year={2026},
  organization={IEEE},
  doi={10.1109/SP63933.2026.00018}
}
```

Bauth method citation will be added upon publication.
