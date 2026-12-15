# Deep Learning Foundations

My study plan starts with how PyTorch stores a tensor and works up to training, evaluating, and serving language models. I build the core operations by hand, check them against PyTorch, and then use them in a model.

The map shows the full curriculum. The code here currently covers tensors, automatic differentiation, neural network training, convolution, and pooling.

[![Deep learning curriculum covering PyTorch foundations, neural network architectures, language model post-training, evaluation and agents, machine learning systems, and research engineering.](docs/curriculum.svg)](docs/curriculum.svg)

[Open the full-size map](docs/curriculum.svg) · [View the Python source](docs/curriculum.py)

## Explore the code

| Question | Where to start |
| --- | --- |
| How can two tensors share the same memory but have different shapes? | [Tensor storage, strides, and views](week1/day1/day1_tensors.py) |
| How does a loss turn into a gradient? | [A scalar autograd engine](week1/day2/micrograd.py) with a check against PyTorch |
| What does PyTorch handle for you during training? | Compare the [manual training loop](week1/day3/day3_manual_mlp.py) with the [`nn.Module` version](week1/day4/day4_module_mlp.py). |
| How do you pick a learning rate and spot overfitting? | [Training script](week1/day6/train.py) and [experiment notes](week1/README.md) |
| How does a convolution slide over an image? | [Nested loops and `unfold`](week2/day8/conv_from_scratch.py), checked against [PyTorch's built-in operations](week2/day8/test_conv.py) |

## Run two quick checks

Run these commands from the repository root in a fresh Python environment.

```bash
python -m pip install torch pytest
python week1/day2/micrograd.py
python -m pytest -q week2/day8/test_conv.py
```

The first script computes the same derivative two ways and prints `PASS` when they agree. The second runs eight tests covering convolution and pooling, including a small edge detector you can check by hand. Neither command downloads a dataset.

## Train the digit classifier

I trained a network with one hidden layer on MNIST and compared seven combinations of learning rate and dropout. The best validation run used a learning rate of 0.003, 20% dropout, and a cosine schedule. It scored **98.20% on 10,000 test images**. Each configuration used one seed, so the small gaps between the top runs are worth treating cautiously.

[Read the results and limitations](week1/README.md) or run the selected configuration locally.

```bash
python -m pip install torch torchvision wandb
python week1/day6/train.py --lr 0.003 --dropout 0.2 --epochs 15 --sched cos
```

The script downloads MNIST on the first run and writes checkpoints under `week1/day6/`. Set `WANDB_MODE=disabled` in your shell to run without sending metrics to Weights & Biases.

To update the roadmap, edit the topic list in [`docs/curriculum.py`](docs/curriculum.py) and run `python docs/curriculum.py`. The diagram generator uses only the Python standard library.

