# RL under Implicit Reward

Blog post: **RL under Implicit Reward: Sample- and Group-wise Updates as Two Sides of the Same Coin**. DPOK,
Flow-GRPO, DiffusionART and FDFO are written as one loss indexed by a matrix of sample-dependent weights, with the
sample-wise and group-wise families at its two extremes.

- `blog.md`: the post.
- `materials/`: its figures and animations (GIF, plus MP4 versions of the walkthroughs).
- `demo/`: the code. `toy.py` reruns every experiment of the post on CPU and rewrites `materials/` (base model,
  reward, the four RL trainers and the two extensions on one weighted loss, metrics, figures); `lesson.py` builds the
  per-method walkthrough videos.
- `check/scripts/`: the verification suite. Every quantitative claim of the post has a script here that
  recomputes it from scratch, using the standard library and NumPy only.
- `index.html`, `site/`: the web page, built from the post with `python site/build.py` (needs `pypandoc_binary`).
  `python site/serve.py` serves it at http://localhost:8000 and rebuilds and reloads it whenever the post, `site/` or
  `materials/` change.

```bash
python demo/toy.py          # rerun the experiments and rewrite materials/
python site/build.py        # rebuild index.html
for f in check/scripts/*.py; do python "$f"; done
```
