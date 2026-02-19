# CLAUDE.md — Adversarial Attacks Repository

This file gives AI assistants the context they need to work effectively in this codebase.

## Repository Overview

This is a collection of standalone Python scripts that implement classic **adversarial example** attack algorithms against neural network image classifiers. Each file is a self-contained, minimal reference implementation of one well-known attack, intended for educational and research purposes in the field of adversarial machine learning.

All scripts target image classification models and operate in a **white-box** threat model (the attacker has full access to model weights and gradients).

## File Structure

```
Adversarial/
├── FGSM.py       # Fast Gradient Sign Method (Goodfellow et al., 2014)
├── PGD.py        # Projected Gradient Descent (Madry et al., 2017)
├── JSMA.py       # Jacobian-based Saliency Map Attack (Papernot et al., 2016)
├── C&W.py        # Carlini & Wagner L2 attack (Carlini & Wagner, 2017)
├── DeelFool.py   # DeepFool attack (Moosavi-Dezfooli et al., 2016)
└── CLAUDE.md     # This file
```

> **Note:** `DeelFool.py` contains a filename typo — the algorithm is correctly called **DeepFool**.

## Attack Summaries

### FGSM.py — Fast Gradient Sign Method
- **Type:** Single-step, untargeted perturbation
- **Key hyperparameter:** `epsilon` (perturbation magnitude, e.g. `0.01`)
- **Mechanism:** Computes the gradient of the loss w.r.t. the input image, then adds `epsilon * sign(gradient)` to maximise loss in one step
- **Usage pattern:** Script-level (no function wrapper); loads ResNet50, a JPEG image, and applies the attack inline. Requires `true_label` to be defined before running.

### PGD.py — Projected Gradient Descent
- **Type:** Multi-step, iterative; generalises FGSM
- **Key hyperparameters:** `epsilon` (L∞ ball radius), `alpha` (step size), `num_iter` (iterations)
- **Mechanism:** Iteratively applies FGSM steps, projecting the perturbation back into the `epsilon`-ball after each step via clamping
- **Entry point:** `pgd_attack(model, input_image, label, epsilon, alpha, num_iter) -> Tensor`

### JSMA.py — Jacobian-based Saliency Map Attack
- **Type:** Feature-selection, targeted
- **Key hyperparameters:** `max_distortion`, `max_iter`
- **Mechanism:** Computes a saliency map from the Jacobian of the model output, identifies the single most influential input feature, and perturbs it iteratively until the target label is predicted
- **Entry point:** `jsma_attack(model, input_image, target_label, max_distortion, max_iter) -> Tensor`

### C&W.py — Carlini & Wagner
- **Type:** Optimisation-based, targeted
- **Key hyperparameters:** `c` (trade-off constant), `max_iter`
- **Mechanism:** Minimises a combined objective: L2 distance between original and perturbed image plus a confidence-based misclassification loss, using L-BFGS optimisation
- **Entry point:** `cw_attack(model, input_image, target_label, c, max_iter) -> Tensor`

### DeelFool.py — DeepFool
- **Type:** Minimum-norm, untargeted
- **Key hyperparameters:** `num_classes`, `overshoot` (small factor to ensure crossing the boundary), `max_iter`
- **Mechanism:** Iteratively finds the closest decision boundary by linearising the model and projecting the input across it; adds a final overshoot to guarantee misclassification
- **Entry point:** `deepfool(image, model, num_classes, overshoot, max_iter) -> Tensor`
- **Known stub:** `compute_perturbation()` in `DeelFool.py` is not fully implemented (body is a placeholder comment `# ...`).

## Technology Stack

| Dependency    | Role |
|---------------|------|
| Python 3.x    | Runtime |
| PyTorch       | Tensor ops, autograd, model loading |
| torchvision   | Pre-trained models (ResNet50), image transforms |
| Pillow (PIL)  | Image loading (FGSM.py only) |

There is no `requirements.txt` or `pyproject.toml`. Install dependencies manually:

```bash
pip install torch torchvision pillow
```

## Common Code Patterns

All scripts share these recurring patterns:

1. **Clone before perturbing** — original images are cloned (`input_image.clone()`) before modification to preserve the clean reference.
2. **Enable gradients on input** — `tensor.requires_grad = True` is set on the perturbed input so autograd can compute input gradients.
3. **Zero model gradients** — `model.zero_grad()` is called before `loss.backward()` to prevent gradient accumulation.
4. **Pixel clamping** — `torch.clamp(..., 0, 1)` keeps pixel values in the valid normalised range after perturbation.
5. **Eval mode** — models should be in `model.eval()` mode (only FGSM.py explicitly sets this; the others assume it).

## Conventions to Follow

- **No shared utilities** — keep each attack self-contained in its own file.
- **Function-wrapped attacks** — FGSM.py is script-style; all newer attacks expose a named function. New implementations should follow the function pattern.
- **Typed returns** — all attack functions return a `torch.Tensor` (the perturbed image).
- **Detach after iterative steps** — call `.detach_()` or `.detach()` when breaking out of the computational graph between iterations (see PGD.py).
- **No training** — this codebase never trains models; all models are loaded pre-trained.
- **No test suite** — there are no automated tests. Verify correctness manually by confirming the model misclassifies the returned adversarial image.

## Known Issues / Technical Debt

| File | Issue |
|------|-------|
| `DeelFool.py` | Filename typo ("Deel" instead of "Deep") |
| `DeelFool.py` | `compute_perturbation()` body is a stub (`# ...`) — calling it will raise a `NameError` or `UnboundLocalError` |
| `FGSM.py` | Uses deprecated `pretrained=True` kwarg (use `weights=models.ResNet50_Weights.DEFAULT` in modern torchvision) |
| `FGSM.py` | `true_label` is referenced but never defined — must be set by the user before running |
| `C&W.py` | Loss function `max(0, ...)` uses Python's built-in `max` on a tensor, which does not behave as intended; should use `torch.clamp(..., min=0)` |
| All files | No input validation, no device handling (CPU/GPU), no batch support |

## Development Workflow

Since there is no package structure, build system, or test runner:

1. **Edit** the relevant `.py` file directly.
2. **Test** by running the script with a real image and model:
   ```bash
   python FGSM.py
   # or
   python PGD.py
   ```
3. **Verify** that the model's predicted class on the returned adversarial image differs from the original prediction.

## Adding a New Attack

1. Create a new `.py` file named after the attack (e.g., `AutoPGD.py`).
2. Implement the attack as a function with the signature:
   ```python
   def attack_name(model, input_image, ...) -> torch.Tensor:
   ```
3. Include an `# Example usage` block at the bottom showing how to call it.
4. Document the key hyperparameters and cite the originating paper in a docstring.
5. Update this file's **File Structure** and **Attack Summaries** sections.

## Research Context

These attacks are used to:
- **Evaluate robustness** of classifiers (audit how easily they can be fooled)
- **Generate training data** for adversarial training (a defence technique)
- **Benchmark** adversarial defences

All implementations assume a **white-box** setting. For black-box attack research, different techniques (transfer-based, score-based, decision-based) would be needed.
