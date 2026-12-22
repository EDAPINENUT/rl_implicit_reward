# Worked examples for RL under Implicit Reward

Open the parent folder’s `index.html` to watch the five films. The four method walkthroughs run for 1:38 each. The separate comparison runs for 1:12 and follows Equation (25) in Section 4.1. Each Dynamics chapter follows the original points from their first update to the end. Select the chapter to play it, or open a link such as `#flow_dpok-dynamics` to start there paused.

## Method walkthroughs

| Time | What to watch |
| --- | --- |
| 0:00 | Zoom in on four specified endpoints around the upper peak. FDFO uses A and D as one given pair. |
| 0:11 | Compute advantages from the baseline used by the method. |
| 0:21 | Evaluate a stored Gaussian transition, the ART covariance, or the FDFO pair product. |
| 0:34 | Evaluate each loss term and take the mean over the points at the chosen time step. |
| 0:48 | Differentiate with respect to each predicted mean. The arrow is the negative derivative of one term before averaging. |
| 1:00 | Take a step on independent outputs, then illustrate endpoint motion with fixed offsets. |
| 1:10 | Continue with those same points at true scale. Recompute the rewards on each step up to step 100. |
| 1:26 | DPOK and ART slow down for steps 80–100. Four close-ups show the motion at 40× and 12× respectively. |
| 1:30 | Flow-GRPO and FDFO show how their rewards became equal and why the points stayed still. |

## Sample-wise and group-wise updates in Section 4.1

| Time | What to watch |
| --- | --- |
| 0:00 | Use the same four endpoints, centered advantages and shared reference in Equation (25). |
| 0:09 | Follow row C of the identity and uniform matrices. Each row selects or averages the local vectors. |
| 0:19 | Compare output directions on identical axes. C points up and right under the identity, up and left under uniform weights. |
| 0:29 | Step the four outputs independently with the same learning rate. Endpoint motion is enlarged 80 times. The reported displacements are unscaled. |
| 0:40 | Return to the true coordinates. Advance the two copies of the same four points to step 2,000. |
| 1:01 | Compare each C’s distance from its position at step 1,900. Both graphs use the same scale. |
| 1:08 | Return to the full view of both sets of trajectories. |

## Interpretation

The examples use specified numbers to evaluate Algorithms 2–4 and 7–8. DPOK uses a given frozen value prediction and stochastic DDIM coefficients. Flow-GRPO uses population standard deviation plus `1e-6` and SDE coefficients. Both omit the Gaussian additive constant. The two coefficient choices give a variance of 1/32. ART uses the RMS-normalized covariance. FDFO uses a single given branch pair and the factor 1/t. All four use one stored step at t = 0.5.

| Method | Target time | Mean loss for this step | Source of each output's direction |
| --- | --- | --- | --- |
| DPOK | 0.25 | 0.056500 | Own transition residual, weighted by reward minus predicted value |
| Flow-GRPO | 0.25 | −0.102132 | Own transition residual, weighted by a group-standardized reward |
| ART | 0 | −1.437455 | The same normalized covariance G for all four |
| FDFO | 0 | −2.889094 | The same H/t for both branches |

The losses have different scales. Their numerical values do not rank the methods. The step of size 0.08 treats the output means as independent variables. With K predictions and negative per-term derivative d, the mean moves by 0.08 d / K. Holding the endpoint offset fixed then gives the illustrated new positions. Magnification, when used, is indicated below the plot. The numerical columns always give the unscaled coordinates. A shared neural network can produce different displacements.

The standalone video illustrates Equation (25) in Section 4.1 with the shared reference used in Section 4.2. It uses the same four centered advantages and the same reference position, the mean of the endpoints. Each local vector is the signed advantage times the offset from that reference. The identity matrix preserves all four vectors. The uniform matrix sends their mean (−0.02475, 0.07375) to every prediction.

## Repeating the output step

Every frame uses the same starting data as the one-step example. Step 0 is the original configuration. Step 1 matches the coordinates from the preceding chapter before any visual magnification. The counter counts output updates, with the diffusion times held fixed. Lines connect successive iterates. Open circles on the full plots mark step 0. The two close-up sequences resample the same reward landscape at higher resolution.

At each step we rescore the current endpoints on the staircase reward, recompute the update, and add it to the independent means and their endpoints. Within each derivative the observed target and the weighting signal are held fixed. Between steps we keep each endpoint’s offset from its mean. DPOK and Flow-GRPO also reuse the original transition residuals. This example has no shared network, resampling, optimizer state or KL penalty. The outcomes below describe these points under those choices.

| Case | What the original points do |
| --- | --- |
| DPOK | With frozen value estimates, B stops at step 19. A, C and D cross reward boundaries and the group repeats every 10 steps. |
| Flow-GRPO | Recompute the group mean and population standard deviation each time. At step 17 all four rewards and all four advantages are zero, away from the peak. |
| ART | Recompute the normalized covariance. The common displacement has length 0.02√2 while the covariance is nonzero. The group oscillates without changing its shape. |
| FDFO | The reward difference vanishes at step 6 when both branches score 0.60. A and D stay distinct. |
| Identity weights | Recompute the shared reference and advantages separately on each side of the comparison. At step 276 all four sample-wise rewards are 0.70 and motion stops. |
| Uniform weights | All four points make the same small shifts. From steps 1,900 to 2,000, C moves up to about 0.000235 units from its step 1,900 position. |

## Rebuild

Run from the blog directory. The existing project environment supplies PyTorch, NumPy, Pillow, PyAV, Matplotlib and pypandoc_binary. The renderer also uses the LaTeX and dvipng executables with Latin Modern, amsmath, amssymb and bm. It uses macOS fonts when available and DejaVu elsewhere.

```sh
python demo/lesson_dynamics.py
python demo/lesson.py --extend
python site/build.py
```

The first command checks each recurrence against the original one-step results and tests the stated behaviors over 5,000 steps. It does not write files. The second command renders just the Dynamics chapters. It copies the existing video packets through the end of Next step or One step and leaves each poster in place. It also works on a film that already has a Dynamics chapter. The streams must use matching encoding settings. The last command rebuilds the article.

For a complete rebuild of the teaching materials, run `python demo/lesson_data.py` to verify the one-step gradients with automatic differentiation and write the numerical examples. Then run `python demo/lesson.py` to render every chapter and poster. Both rendering modes accept one or more of `dpok`, `flowgrpo`, `art`, `fdfo` and `compare`. For instance, `python demo/lesson.py --extend art` updates only the final ART chapter.
