# Adaptive Crop-and-Zoom Agent

Recruitment problem repo. Read this fully before touching any code.

---

## Problem Statement

You have a high-resolution image and a vague query like _"find something out of place"_. You **cannot** pass the full image to any model. Your agent must navigate the image by requesting crops one at a time, deciding at each step where to look next based on what it has already seen.

The hard part is not detection. It is the **search policy**: how the agent decides which region to crop next, when to zoom in vs out, and when to stop.

### What this is testing

Most detection problems hand you a clean input and ask for a clean output. This one does not. Here the agent must:

- maintain state across steps (what have I seen, what looked suspicious, where have I already been)
- make a decision under uncertainty (is this region worth zooming into, or should I keep scanning)
- know when to stop (commit to a final bounding box without being told "you are done")

An LLM given this problem in one shot will hallucinate a plausible-sounding search strategy but cannot actually run the loop, observe outputs, and update. The feedback cycle is the problem.

### Formal setup

```
Given:
  - image I of shape (1024, 1024, 3)
  - query string q (e.g. "find the defective region")
  - a crop oracle: crop(I, x, y, w, h) -> noisy image patch

Constraints:
  - full image I cannot be passed to any vision model directly
  - each crop call costs ceil(w * h / 256²) budget units, minimum 1
    (a 512×512 crop costs 4 units; a 1024×1024 crop costs 16 — impossible on budget)
  - total budget: 7 units per image
  - crops are delivered with Gaussian blur (r=2.0) + Gaussian noise (σ=25)
    — raw pixel statistics are unreliable; pure edge detection fails
  - agent must emit a final bounding box (x, y, w, h) and an anomaly map
  - min crop size: 64px in each dimension

Goal:
  - localise the defect region in as few budget units as possible
```

### Evaluation

Two metrics, both matter:

1. **IoU with ground truth** (`submission_eval.py`) — final predicted bbox vs annotated defect mask. Counted as "found" at IoU ≥ 0.3. Headline metric: mean IoU across 30 seeded held-out images.

2. **Official MVTec AU-PRO + AU-ROC** (`mvtec_official_eval.py`) — pixel-level localisation quality via the area under the PRO curve (FPR ≤ 0.3), and image-level anomaly classification. Uses `agent.anomaly_map()` output — a float32 (H, W) score map, **masked to only the regions the agent actually observed**.

### Why the dummy baseline is bad

The dummy agent does a naive grid scan with an edge detector. On clean images this works marginally. With blur+noise at the levels set here, the expected noise gradient (~40px) exceeds typical hazelnut texture gradients (~10–20px). Edge scores become noise-dominated:

| Agent | AU-PRO | AU-ROC | budget used |
|---|---|---|---|
| dummy (clean) | 0.561 | 0.646 | 7/7 |
| **dummy (current, noisy)** | **0.473** | **0.380** | 7/7 |
| random baseline | ~0.35 | ~0.50 | — |

AU-ROC < 0.5 means the dummy performs *worse than random* at image-level classification. The noise breaks edge-based reasoning. A vision model is required to beat this.

---

## Dataset: MVTec AD — Hazelnut

Uses the **hazelnut** category from MVTec Anomaly Detection. Pinned to this category only.

- 1024×1024 resolution
- 4 defect types in test set: `crack`, `cut`, `hole`, `print`
- pixel-precise ground truth masks for every defect

**Download:**

```bash
python -m data.download
```

**Inspect:**

```bash
python -m data.inspect
python -m data.inspect --defect crack --n 4
```

---

## Repo Structure

```
crop_zoom_agent/
├── env/
│   └── environment.py        # CropEnv — only interface to the image
├── agent/
│   ├── base_agent.py         # BaseAgent: step(), should_stop(), predict(), anomaly_map()
│   └── dummy_agent.py        # naive grid scan baseline — beat this
├── data/
│   ├── download.py           # download + verify hazelnut dataset
│   ├── inspect.py            # print dataset summary and sample bboxes
│   └── loader.py             # MVTecLoader with ground-truth bbox extraction
├── mvtec_ad_evaluation/      # official MVTec evaluation scripts (unmodified)
├── outputs/                  # visualisations, reports, anomaly maps go here
├── tests/
│   └── test_env.py           # 11 sanity checks for CropEnv (no dataset needed)
├── run.py                    # run agent on one image + visualise
├── evaluate.py               # quick batch eval during development
├── submission_eval.py        # OFFICIAL evaluator — IoU score, do not modify
├── mvtec_official_eval.py    # OFFICIAL evaluator — AU-PRO/AU-ROC, do not modify
├── TODO.md                   # your work starts here
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
python -m data.download
python -m tests.test_env
```

Run the dummy agent on one image to verify everything works:

```bash
python run.py --defect crack --index 0
```

---

## Agent Interface

Subclass `BaseAgent` and implement four methods:

```python
class BaseAgent(ABC):
    def step(self, obs: Observation) -> Tuple[int, int, int, int]:
        """Return (x, y, w, h) of next crop to request."""

    def should_stop(self, obs: Observation) -> bool:
        """Return True to stop and emit prediction."""

    def predict(self) -> Tuple[int, int, int, int]:
        """Return final predicted bounding box (x, y, w, h)."""

    def anomaly_map(self) -> np.ndarray:
        """Return float32 (H, W) score map. Only observed pixels are used."""
```

`Observation` fields:
- `crop` — `np.ndarray` uint8 (H, W, 3), or `None` on reset
- `crop_coords` — `(x, y, w, h)` of delivered crop in image space
- `step_count` — total budget consumed so far
- `step_cost` — budget cost of this specific crop
- `image_shape` — `(H, W)` of the full image

`BaseAgent` also exposes `self.steps_remaining` (computed from `max_steps - last step_count`).

### Cost model

```
cost = max(1, ceil(w * h / 256²))
```

Computed on **requested** dimensions before clipping. A crop near the image edge that clips to a smaller patch still costs the full requested price.

---

## Submitting

1. Implement your agent in `agent/your_agent.py` by subclassing `BaseAgent`.
2. Register it in **both** `submission_eval.py` and `mvtec_official_eval.py` (clearly marked comments in each).
3. Run both official evaluators:

```bash
python submission_eval.py --agent your_agent
python mvtec_official_eval.py --agent your_agent
```

4. Include `outputs/submission_report.json` and `outputs/mvtec_metrics/your_agent_official_metrics.json` in your submission zip.
5. Include a `WRITEUP.md` answering the questions in `TODO.md`.

**Submit:** zip of the entire repo including both report files and `WRITEUP.md`.

---

## Development workflow

```bash
# run on one image, saves visualisation to outputs/
python run.py --defect crack --index 0 --agent your_agent

# quick eval on N images (fast, not official)
python evaluate.py --agent your_agent --n 10

# official IoU evaluator
python submission_eval.py --agent your_agent

# official AU-PRO/AU-ROC evaluator
python mvtec_official_eval.py --agent your_agent
```
