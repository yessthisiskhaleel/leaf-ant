# Leaf Ant Flash by PlutoAI

Publisher: [plutosi.one](https://plutosi.one).
Python package: `leafant[text]`. Model identifier: `leaf-ant-flash`.
Architecture revision: flash/1. Status: architecture preview requiring cloud
training and benchmark validation.

## Architecture

```mermaid
flowchart LR
    S[Text or JSON state] --> E[Shared multilingual encoder]
    Q[Question instructions] --> E
    O[Independent option sequences] --> E
    E --> C[Question-conditioned option-to-state attention]
    C --> M[Adaptive option-set mixer]
    M --> D[Choice / Boolean / ordinal probabilities]
    E --> A[Question-conditioned error head]
    D --> A
    D --> G[Calibration and decision gates]
    A --> G
    G --> R[Typed answers or declined decisions]
```

The candidate uses multilingual-e5-small as a shared encoder. State tokens,
question instructions, and each option are encoded independently. Repeated option
and question encodings can be reused by a byte-bounded inference cache. Each new
state is encoded again, and all state-dependent decisions are recomputed.

Option tokens attend to state representations whose key/value projections are
shared across options. Question representations condition both option scoring
and the error head. The latter can distinguish decision questions on the same
state rather than seeing only one state vector and probability statistics.

For up to 256 options, the mixer uses full set attention. Larger questions exchange
information through 16 learned summaries. This inducing-point approach uses
O(K * R) attention pairs per layer for K options and R summaries, instead of
O(K squared). Independent option encoding and option-to-state attention still
cost work proportional to K; this architecture does not make high-K requests free.
The current choice API accepts at most 512 options per question.

During training, small questions use the summary branch with probability 0.25.
This lets both branches receive updates even when available real schemas have
fewer than 257 options. Inference uses the fixed threshold consistently on every
host; the branch does not change with device or batch composition. Interrupted
resume checkpoints already retain the Torch RNG state controlling training routes.

The branch is selected per question. A two-option question continues to use full
attention when it shares a batch with a 150-option question. Padded options are
masked and cannot affect the summaries. No positional embeddings are attached
to option slots, so choice probabilities are permutation equivariant in inference
within floating-point tolerance. Ordinal criteria have a meaningful fixed order.

The summary mixer is inspired by [Set Transformer](https://arxiv.org/abs/1810.00825).
It is a deliberate capacity/computation tradeoff: compression can lose useful
candidate interactions. Cloud ablations against set_mixer: transformer are needed
to determine whether it improves the accuracy/latency tradeoff on real tasks.

CPU profiling of a 384-dimensional head with random weights, one question and two
CPU threads found full attention faster at 77/150 options and summary attention
about 1.27x faster at 512. The default threshold of 256 avoids the measured
medium-set regression. These are head-only FP32 measurements, not trained-model
accuracy or GPU benchmarks. See flash_mixer_cpu_evidence.json.

## Runtime and model size

| Purpose | Dependencies |
|---|---|
| Base library | Python 3.10+, NumPy 1.26+, Hugging Face Hub client |
| Flash encoder inference (`text` extra) | PyTorch 2.6+, Transformers 4.57 to below 5, safetensors, sentencepiece |
| HTTP endpoint | fastapi >=0.110; uvicorn >=0.27 |
| Cloud training | Inference dependencies; datasets >=4,<5; pyyaml; pytest |

From the extracted package directory:

```bash
python -m pip install -e ".[text]"
python -m pip install -e ".[text,serve]"
python -m leafant.serve --checkpoint results/cloud-run/checkpoint --device cpu
```

Select CUDA for inference on a supported GPU. The training configuration
targets a single 16 GB GPU and uses mixed precision and gradient checkpointing.
Memory use and training throughput depend on the device and input lengths.
CPU inference is supported, but Flash CPU latency has not been measured with a
trained checkpoint. Initial downloads are needed; new saved HF checkpoint folders
include encoder configuration and tokenizer files for offline loading.

The Flash configuration has 123,749,475 parameters, including 117,653,760 in the
encoder and 6,095,715 in the decision architecture. FP32 weights alone are
0.495 GB (0.461 GiB). FP32 weights plus tokenizer files are expected to occupy roughly 0.5 GB. Mixed
precision training leaves the saved master weights in FP32. Retaining model.pt,
best.ckpt and last.ckpt is approximately 2.5 GB, excluding dataset/HF caches.
The Python/PyTorch environment and inference activations require additional
disk/RAM/VRAM. See model_size_estimate.json for the parameter calculation.

## Decision policy

Leaf Ant Flash does not generate text or consume a special system-message role.
[The decision policy template](../prompts/decision_policy.md) is supplied for
question instructions and training-data annotation. The default pipeline does
not prepend it automatically. Any adopted policy must appear consistently in
training and inference within the question token budget.

Declining a decision is enforced by calibrated gates, not by prompt wording.
The error head predicts incorrect decisions. Explicit evidence insufficiency,
instruction hierarchy and prompt-injection robustness require labeled examples
and dedicated held-out evaluation; they are not established by the template.

## Validation and release requirements

Local checks cover permutation equivariance at K=2,32,33,77,150,256,257,512, padding
isolation, mixed-size batch independence, all three primitives, question-conditioned
error features, cache parity and checkpoint round trips. They use random tiny
models and perform no optimizer steps or local training. The optional cloud test
checks FP16 updates through both mixer branches and reloads a trained checkpoint.
An opt-in interrupted FP16 resume check includes Flash's stochastic branch routing.

The multilingual splits and validation samples retain task/language strata.
Selection macro-averages languages within a task, then tasks, and logs individual
language accuracies and sample counts. Small sample point estimates are noisy.
MASSIVE sampling preserves the full source-split label vocabulary.
The typed-decisions scorer retains teacher distributions and continuous gold
scores and reports distribution-mode accuracy, KL, soft Brier, TV and ten-bin ECE.
Its formulas match the public scorer on 245 live-source decisions; missing
responses are counted against accuracy and prevent complete distribution-quality
results. See public_dataset_scoring_evidence.json for the numerical parity check.
Teacher agreement alone does not establish correctness on real applications.

Before calling this a competitive release, train Flash on the cloud, compare the
same frozen cases against Laya's relevant checkpoints and an accessible Jev
endpoint, measure CPU/GPU cold and warm inference, and confirm on untouched cases
and repeated seeds. Browser task success needs separate Karpo runtime evaluation
with the same browser environment and System 2 model. Flash currently accepts
text/JSON and has no screenshot encoder.

Neither the new mixer nor branding establishes superiority. No trained Flash
checkpoint or all-benchmark victory is available in this workspace yet.
