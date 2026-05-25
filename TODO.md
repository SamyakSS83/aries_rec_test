# TODO

Work through these in order. Do not skip ahead.

---

## Phase 1 - understand the environment

- [ ] Run `python -m data.download` and wait for the dataset.
- [ ] Run `python -m data.inspect` and look at what hazelnut defects actually look like. Note the image resolution and typical bbox sizes.
- [ ] Run `python -m tests.test_env` and make sure all 6 checks pass.
- [ ] Read `env/environment.py` fully. Understand what `CropEnv.step()` returns, what it costs, and what happens when you hit the limit.
- [ ] Run `python run.py --defect crack --index 0` and open the visualisation in `outputs/`. Look at how the dummy agent wastes its budget.
- [ ] Read `agent/dummy_agent.py`. Understand exactly why it is bad. There are comments listing its problems.

---

## Phase 2 - build your agent

- [ ] Create `agent/your_agent.py` by subclassing `BaseAgent` from `agent/base_agent.py`.
- [ ] Implement `step(self, obs)` — given the current observation, return the next crop `(x, y, w, h)`.
- [ ] Implement `should_stop(self, obs)` — return `True` when you are confident enough.
- [ ] Implement `predict(self)` — return your final bounding box.

You can use any vision model inside `step()`. You cannot pass the full image to it. Everything else is fair game.

---

## Phase 3 - iterate

- [ ] Run `python evaluate.py --agent your_agent --n 10` and look at the per-image breakdown.
- [ ] Find the images where your agent uses the most steps. Why? Fix it.
- [ ] Find the images with the lowest IoU. Why? Fix it.
- [ ] Try at least two different search strategies and compare them. Write down what you learned.

---

## Phase 4 - official eval and write-up

- [ ] Run `python submission_eval.py --agent your_agent`. Read the report carefully.
- [ ] Register your agent in `submission_eval.py` as instructed in the file comments.
- [ ] Create `WRITEUP.md` and answer these questions (one paragraph each):
  - What is your search policy and why did you choose it?
  - What does your `should_stop` condition check for?
  - What failure modes did you observe and how did you handle them?
  - If you had 3 more days, what would you try next?

---

## Submission checklist

- [ ] `agent/your_agent.py` exists and subclasses `BaseAgent`
- [ ] `submission_eval.py` has your agent registered
- [ ] `python submission_eval.py --agent your_agent` runs without errors
- [ ] `outputs/submission_report.json` exists
- [ ] `WRITEUP.md` answers all four questions
- [ ] Repo zipped and sent

---

