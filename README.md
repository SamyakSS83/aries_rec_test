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
  - image I of shape (H, W, 3), high resolution (typically 900x900 or larger)
  - query string q (e.g. "find the defective region")
  - a crop oracle: crop(I, x, y, w, h) -> image patch

Constraints:
  - full image I cannot be passed to any vision model directly
  - each call to crop() counts as one step
  - agent must emit a final bounding box (x, y, w, h) when it decides to stop
  - hard step limit: 30 steps per image during evaluation

Goal:
  - localize the target region in as few steps as possible
```

### Evaluation

You are scored on two things:

1. **Steps to localization** — how many crop calls did you make before emitting the final answer. Budget is 30. Hitting the limit is penalised.
2. **IoU with ground truth** — how well does your final bounding box overlap the annotated defect region. A prediction counts as "found" at IoU >= 0.3. The headline metric is mean IoU across 30 held-out images.

A greedy agent that crops every grid cell will eventually find the target but will exhaust the step budget. The interesting question is whether you can do better, and whether you can explain why.

---

## Dataset: MVTec AD — Hazelnut

This repo uses the **hazelnut** category from the MVTec Anomaly Detection dataset. We pin to this category only.

- ~500 images, 1024x1024 resolution
- 4 defect types in the test set: `crack`, `cut`, `hole`, `print`
- pixel-precise ground truth masks for every defect
- free to download, research use only

**Download:**

```bash
python -m data.download
```

This will download `hazelnut.tar.xz` from the MVTec website (~180MB), extract it, and verify the directory structure. If the automated download fails (MVTec requires license acceptance on the website), the script will print manual download instructions.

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
│   └── environment.py        # CropEnv class - the only interface to the image
├── agent/
│   ├── base_agent.py         # BaseAgent with abstract step(), should_stop(), predict()
│   └── dummy_agent.py        # naive grid scan baseline - you need to beat this
├── data/
│   ├── download.py           # download + verify hazelnut dataset
│   ├── inspect.py            # print dataset summary and sample bboxes
│   └── loader.py             # MVTecLoader with ground truth bbox extraction
├── outputs/                  # visualisations and reports go here
├── tests/
│   └── test_env.py           # sanity checks for CropEnv (no dataset needed)
├── run.py                    # run your agent on a single image + visualise
├── evaluate.py               # quick batch eval during development
├── submission_eval.py        # OFFICIAL evaluator - this is how we score you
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

## Submitting

1. Implement your agent in `agent/your_agent.py` by subclassing `BaseAgent`.
2. Register it in `submission_eval.py` (there is a clearly marked comment where to add it).
3. Run the official evaluator:

```bash
python submission_eval.py --agent your_agent
```

4. Include `outputs/submission_report.json` in your submission zip.
5. Include a `WRITEUP.md` answering the questions in `TODO.md`.

**Submit:** a zip of the entire repo including `outputs/submission_report.json` and `WRITEUP.md`.

---

## Development workflow

```bash
# run on one image, saves visualisation to outputs/
python run.py --defect crack --index 0 --agent your_agent

# quick eval on N images during development (not the official eval)
python evaluate.py --agent your_agent --n 10

# official eval (run this before submitting)
python submission_eval.py --agent your_agent
```
