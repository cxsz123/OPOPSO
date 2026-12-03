# OPOPSO

Official Python implementation of the paper:

> **Reinforcement learning-augmented particle swarm optimization with orthogonal perturbation operator for multi-UAV path planning**
> Duohua Wang, Weifeng Gao\*, Zhengjun Wang, Hong Li, Jin Xie
> *Knowledge-Based Systems*, Vol. 352, 2026, 117008
> DOI: [10.1016/j.knosys.2026.117008](https://doi.org/10.1016/j.knosys.2026.117008)

OPOPSO is a particle swarm optimization variant for **multi-UAV cooperative 3D path planning** in complex terrain, where UAVs share a common start point and target point. The repository contains the full algorithm, the D3QN-based adaptive parameter controller, and all scripts needed to reproduce the CEC2017 benchmark experiments.

---

## Highlights

OPOPSO addresses three weaknesses of standard PSO — premature convergence, fixed interaction topology, and manually tuned parameters — with four components:

| Component | Idea |
|---|---|
| **Orthogonal perturbation operator** | A perturbation direction orthogonal to the exemplar-difference direction is built by Gram–Schmidt orthogonalization and mixed with it by an angle θ. θ = 0 degenerates to the traditional update rule; θ > 0 lets particles escape local optima. |
| **Dynamic topology reorganization** | The D3QN agent selects the topology size online. Particles are randomly partitioned into stochastic topologies, sorted by fitness, and guided by one elite exemplar E1 plus one randomly chosen effective exemplar E2. |
| **Reinforcement-learning parameter control** | Parameter selection is formulated as an MDP and solved by a Dueling Double DQN with prioritized experience replay. State = (FES ratio, population diversity, cosine similarity of consecutive direction vectors); action = (topology size, φ, θ_max). |
| **Dual reward + population reduction** | Reward combines an internal term (normalized individual fitness improvement) and a global-progress term, mitigating sparse rewards. Population size decreases linearly from 1000 to 100 along FES/FES_max. |

---

## Repository Structure

```
OPOPSO/
├── config.py               # global settings: dimension, FES budget, population sizes, function list
├── evolution_env.py        # PSO environment: orthogonal perturbation, topology sampling,
│                           #   dynamic population reduction, state features, dual reward
├── d3qn_agent.py           # Dueling Double DQN with prioritized replay buffer
├── training_models.py      # train the agent on CEC2017, then test (35 runs/function by default)
├── cec2017_run.py          # evaluate a trained agent on CEC2017 for D = 30/50/100, export Excel
├── cec2017_py/             # pure-Python CEC2017 benchmark suite (f1–f30) + data.pkl
├── models/
│   └── finally.pth         # trained D3QN weights (used by cec2017_run.py)
└── data/
    ├── 30D.xlsx / 50D.xlsx / 100D.xlsx    # experimental results
    ├── OPOPSO_*_curve.xlsx                # convergence curves
    └── path.xlsx                          # path-planning data
```

---

## Requirements

- Python 3.9 / 3.10 (tested)
- Packages:

```bash
pip install torch numpy pandas xlsxwriter openpyxl
```

CUDA is optional; `config.py` falls back to CPU automatically.

```bash
git clone https://github.com/cxsz123/OPOPSO.git
cd OPOPSO
```

No external benchmark download is required: `cec2017_py/data.pkl` already contains the shift and rotation data of CEC2017.

---

## Usage

**1. Train the parameter-selection agent** (120 shuffled rounds over the 29 functions)

```bash
python training_models.py
```

This writes `models/your_model.pth` and a test log under `logs/`.

**2. Evaluate on CEC2017 for D = 30 / 50 / 100**

```bash
python cec2017_run.py
```

The script loads `models/finally.pth`, runs all 29 functions (f2 excluded) in parallel, and writes:

```
excel_result/D3QN_OPOPSO_dim30_test_results.xlsx
excel_result/D3QN_OPOPSO_dim50_test_results.xlsx
excel_result/D3QN_OPOPSO_dim100_test_results.xlsx
```

Each workbook contains a `汇总信息` sheet (mean / standard deviation of the final error per function, error = best fitness − 100·f_id) and one sheet per function holding the 51-point convergence record (initialization + 50 equally spaced FES levels).

---

## Experimental Settings

Defaults in `config.py`, matching the paper:

| Item | Value |
|---|---|
| Dimensions | 30 / 50 / 100 |
| Search space | [−100, 100]^D |
| FES_max | 10⁴ × D |
| Initial / target population | 1000 / 100 (linear reduction) |
| Functions | f1–f30 except f2 (29 functions) |
| Topology size | 3–30 (step 1) |
| θ_max | 0–0.75 rad (step 0.05) |
| Diversity parameter φ | 0.05–0.40 (step 0.05) |
| Action space | 28 × 16 × 8 = 3584 discrete actions |
| Training epochs Q | 120 |
| Evaluation runs per function | 35 (paper); `TEST_RUNS_PER_FUNC` in `cec2017_run.py` |

D3QN hyperparameters (`d3qn_agent.py`): γ = 0.99, learning rate 1e-3, batch size 128, ε 1.0 → 0.01 with decay 0.998, soft update τ = 0.005, replay capacity 10⁵, PER with α = 0.6, β 0.4 → 1.0.

---

## Results

On CEC2017, OPOPSO obtains the best average Friedman rank among the seven compared PSO variants — **2.00 (30-D), 2.29 (50-D), 2.00 (100-D)** — and its rank improves as the dimension increases, indicating better adaptability to high-dimensional problems. On the eight multi-UAV 3D path-planning scenarios (2/3/4 UAVs), OPOPSO ranks first among both the PSO variants and the nine other advanced algorithms, with a lower standard deviation than its competitors.

Statistical testing follows the paper: Wilcoxon rank-sum test with Holm–Bonferroni correction (+, =, −) and the Friedman test.

---

## Notes

- `training_models.py` saves `models/your_model.pth`, while `cec2017_run.py` loads `models/finally.pth`. Rename the trained file, or point `final_model_path` at your own weights.
- `TEST_RUNS_PER_FUNC` in `cec2017_run.py` defaults to 1 for a quick sanity check; set it to 35 to reproduce the paper's statistics.
- `NUM_PROCESSES = 10` controls the worker pool size; adjust it to your CPU count.
- The path-planning module itself is not included in this release; `data/path.xlsx` holds the corresponding experimental data.

---

## Third-Party Code

`cec2017_py/` is the pure-Python CEC2017 benchmark suite by Duncan Tilley, redistributed here for convenience. Please retain its original attribution when reusing this repository.

---

## Citation

If you use this code or the OPOPSO algorithm in your work, please cite:

```bibtex
@article{wang2026opopso,
  title   = {Reinforcement learning-augmented particle swarm optimization with
             orthogonal perturbation operator for multi-UAV path planning},
  author  = {Wang, Duohua and Gao, Weifeng and Wang, Zhengjun and Li, Hong and Xie, Jin},
  journal = {Knowledge-Based Systems},
  volume  = {352},
  pages   = {117008},
  year    = {2026},
  doi     = {10.1016/j.knosys.2026.117008}
}
```


---

## Contact

- Duohua Wang — 24071231204@stu.xidian.edu.cn
- Weifeng Gao (corresponding author) — gaoweifeng2004@126.com

## License

Released for academic and research use. Please contact the authors for other purposes.
