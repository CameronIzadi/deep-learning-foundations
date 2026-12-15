"""Generate the curriculum diagram with the Python standard library.

Run python docs/curriculum.py to refresh docs/curriculum.svg.
"""

from html import escape
from pathlib import Path

# Heading, branch color, background tint, and (topic, learning objective) pairs.
PATH = [
    (("PyTorch", "foundations"), "#24579a", "#eaf2fc", [
        ("Python and algorithms", "Solve problems with data structures and recursion."),
        ("Tensors", "Index, reshape and broadcast multidimensional data."),
        ("Autograd", "Compute gradients with backpropagation."),
        ("Training loops", "Train a neural network and diagnose overfitting."),
    ]),
    (("Neural network", "architectures"), "#116c82", "#e6f5f8", [
        ("Computer vision", "Build CNNs with convolutions and pooling."),
        ("Transformers", "Implement self-attention and train a small GPT."),
        ("Efficient architectures", "Use a KV cache and route tokens to expert layers."),
    ]),
    (("Language model", "post-training"), "#226c55", "#e8f5ee", [
        ("Fine-tuning", "Adapt a pretrained model with SFT and LoRA."),
        ("Preference learning", "Train on pairs of ranked responses with DPO."),
        ("Distillation", "Teach a smaller model to imitate a larger one."),
        ("Reinforcement learning", "Train with GRPO using verifiable rewards."),
    ]),
    (("Evaluation", "and agents"), "#604594", "#f1edfb", [
        ("Model evaluation", "Build benchmarks and calibrate automated judges."),
        ("Tool use", "Build an agent that calls tools and checks results."),
        ("Retrieval and memory", "Select and retain context across a long task."),
    ]),
    (("Machine learning", "systems"), "#93436a", "#fbedf3", [
        ("Profiling", "Find bottlenecks in GPU time and memory use."),
        ("Inference", "Quantize weights and serve language models."),
        ("Distributed training", "Compare DDP and FSDP across multiple GPUs."),
    ]),
    (("Research", "engineering"), "#954716", "#fff1e4", [
        ("Experiment design", "Run ablations and quantify uncertainty."),
        ("Reproducibility", "Replicate a paper’s results across random seeds."),
        ("Open source", "Write tests, review code and submit changes."),
        ("Communication", "Present results in a report and a technical interview."),
    ]),
]

WIDTH, ROW, GAP = 1210, 37, 22


def sections():
    top = 54
    for heading, ink, fill, goals in PATH:
        height = len(goals) * ROW
        yield top, height, heading, ink, fill, goals
        top += height + GAP


def draw():
    height = 54 + sum(len(goals) * ROW + GAP for *_, goals in PATH)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">Deep learning curriculum</title>',
        '<desc id="description">A learning path from PyTorch foundations through '
        'neural architectures, language model post-training, evaluation, agents, '
        'machine learning systems and research engineering.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, Helvetica, Liberation Sans, sans-serif" fill="#192d40">',
    ]

    def text(x, y, value, size, options=""):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" {options}>{escape(value)}</text>')

    def line(path, color, width=2):
        out.append(f'<path d="{path}" stroke="{color}" stroke-width="{width}" fill="none"/>')

    for x, name in [(26, "LEARNING PATH"), (333, "TOPIC"), (605, "WHAT YOU LEARN TO DO")]:
        text(x, 29, name, 16, 'fill="#526478" font-weight="bold" letter-spacing="2"')
    line("M26 44 H1184", "#afbbc8", 1.5)

    previous = None
    for top, height, heading, ink, fill, goals in sections():
        center = top + height / 2
        first, last = top + ROW / 2, top + height - ROW / 2
        if previous:
            line(f"M146 {previous + 42} V{center - 54}", "#8595a4", 2)
            out.append(f'<path d="M139 {center - 56} h14 l-7 10 Z" fill="#8595a4"/>')
            line(f"M322 {top - GAP / 2} H1184", "#d4dde4", 1.2)
        previous = center
        out.append(f'<rect x="26" y="{center - 42}" width="240" height="84" rx="7" '
                   f'fill="{fill}" stroke="{ink}" stroke-width="1.7"/>')
        for index, value in enumerate(heading):
            text(146, center - 6 + 28 * index, value, 23.5,
                 f'fill="{ink}" text-anchor="middle" font-weight="bold" '
                 'font-family="Georgia, Times New Roman, Liberation Serif, serif"')

        line(f"M266 {center} H292", ink)
        line(f"M315 {first} h-13 q-10 0 -10 10 V{last - 10} q0 10 10 10 h13", ink)
        for index, (topic, objective) in enumerate(goals):
            y = first + ROW * index
            if first < y < last:
                line(f"M292 {y} H315", ink)
            out.append(f'<circle cx="315" cy="{y}" r="4.2" fill="{ink}"/>')
            text(333, y + 6.5, topic, 20, 'font-weight="bold"')
            text(605, y + 6.5, objective, 20, 'fill="#2f4457"')

    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    Path(__file__).with_suffix(".svg").write_bytes(draw().encode("utf-8"))

