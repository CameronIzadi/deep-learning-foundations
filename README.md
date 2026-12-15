# Deep Learning Foundations

A hands-on, 12-week curriculum for Python programmers who want to understand how neural networks learn. You start by tracing a gradient through a few lines of Python. By the end, you can fine-tune a language model, design tests for its answers, and measure whether a change made it better.

## Start here

| Study plan | What you'll build | Interactive version |
| --- | --- | --- |
| [**Weeks 1–4 · Deep learning foundations**](plans/4-week-dl-plan.md) | A small autograd engine, an image classifier, and a GPT-style transformer. Change one part of the model at a time to see what affects training. | [HTML checklist](plans/4-week-dl-plan.html) |
| [**Weeks 5–12 · Post-training track**](plans/weeks-5-12-post-training-track.md) | An evaluation suite for comparing fine-tuning and reinforcement learning methods, plus an agent that uses tools. Reproduce a published result and report how much it varies across runs. | [HTML checklist](plans/weeks-5-12-post-training-track.html) |

Most study days take four to five hours. If you can already implement self-attention and train a small transformer, you can start with the post-training track.

Open either plan on GitHub and expand a day to see its exercises and time estimates. To check off tasks, download the corresponding HTML file and open it in your browser. Progress stays in that browser.

[![Curriculum map with 21 learning objectives across PyTorch, neural network architectures, post-training, evaluation and agents, ML systems, and research engineering.](docs/curriculum.svg)](docs/curriculum.svg)

## Try a lesson

**How does a model know which way to change a weight?** In the [autograd exercise](week1/day2/micrograd.py), a tiny model multiplies an input of 2 by a weight of 3. Its prediction is 6 and its target is 10. Before running the script, predict whether increasing the weight will raise or lower the squared error.

Run these commands from the repository root in a Python 3.11 environment.

```bash
python -m pip install torch pytest
python week1/day2/micrograd.py
```

Both implementations should give a gradient of `-16.0`. The negative sign tells you that increasing the weight slightly will reduce the error. The script prints `PASS` when its result matches PyTorch.

## Explore the code

The plans cover the full curriculum. The runnable examples here currently extend through the first convolution and pooling exercises.

- **Tensor storage.** [Follow an index into memory](week1/day1/day1_tensors.py) to see how shape and stride let two views share the same data.
- **Training loops.** Compare the [manual weight updates](week1/day3/day3_manual_mlp.py) with the [`nn.Module` implementation](week1/day4/day4_module_mlp.py) to see what PyTorch handles for you.
- **Model selection.** Use the [MNIST experiment guide](week1/README.md) to explore learning rates, dropout, overfitting, and checkpoint recovery.
- **Computer vision.** Compare [sliding windows and `unfold`](week2/day8/conv_from_scratch.py), then run `python -m pytest -q week2/day8/test_conv.py` to check convolution and pooling against PyTorch.
