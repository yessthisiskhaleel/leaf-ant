# Leaf Ant Flash benchmarks

Leaf Ant has two measured configurations. The native 4B reader answers general text and JSON questions. The CPU specialist answers registered questions across four workflows. The charts identify the reader and test used for each measurement.

## S1Bench

The 4B reader answered 2,791 of 3,880 public questions correctly. The headline **72.01%** is the average accuracy across 13 tasks, with equal weight per task. Jev 1.13’s **76.10%** comes from its published per-task results. Laya Vega’s **46.81%** comes from a replay on the same questions. [S1Bench dataset loader](https://github.com/InterfazeAI/lev/blob/79e1661aeb42dadebc144753a4f37117510952ee/packages/lev/src/lev/data/s1bench.py) · [Jev archive](https://github.com/InterfazeAI/lev/blob/79e1661aeb42dadebc144753a4f37117510952ee/docs/charts/logs/jev-s1bench-2026-09-24.txt)

![S1Bench accuracy for Leaf Ant 4B, Jev 1.13, and Laya Vega, plus Leaf Ant and Vega error rates on 1,941 answers per model.](../assets/s1bench.png)

For the error comparison, Vega’s routing policy chose to answer 1,941 questions. Leaf Ant selected its highest-confidence questions within each task, matching the number Vega answered there. Leaf Ant made **385 errors** and Vega made **929**. Each model chose its own questions within that budget.

![All 13 S1Bench tasks, with three model bars for each task.](../assets/s1bench-tasks.png)

Leaf Ant scored higher than Vega on 11 of 13 tasks. Vega led on Civil Comments and SummEval relevance. Jev led Leaf Ant on 10 of 13 tasks.

### Multilingual text

The 4B reader answered **286/350 English** and **273/350 German** MASSIVE intent questions correctly. These are two locale splits of the same intent classification task. [MASSIVE dataset](https://huggingface.co/datasets/AmazonScience/massive)

## Typed workflows

The CPU specialist, archived Jev 1.13, and the archived Laya typed specialist each answered the same 2,000 questions. This chart scores every answer. For ordinal questions, the benchmark compares the most probable level to the reference label.

![Accuracy by workflow. Overall, Leaf Ant CPU scored 73.90%, archived Jev scored 73.80%, and archived Laya typed scored 76.55%.](../assets/workflow-benchmarks.png)

The Leaf Ant–Jev difference was **+0.10 percentage points**, with a paired 95% interval of **−2.45 to +2.60 points**. Laya’s typed specialist led overall. Leaf Ant led both on invoice processing and trailed both on customer service and security incidents. [Typed-decisions dataset](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)

### Pilot accuracy and coverage

Coverage is the share of questions Leaf Ant answers. The curve shows what happens as the threshold changes. At the highlighted **0.75** confidence floor, it answered **342 of 2,000** questions and made **6 errors** among those answers. The pilot scores the rounded decision it actually returns for ordinal questions.

![At the pilot threshold, Leaf Ant answered 17.1% of workflow questions and got 98.25% of those answers right.](../assets/workflow-pilot-coverage.png)

This threshold is qualified for human review on the registered schemas. Automated production decisions need an error and coverage estimate from the intended live workflow.

## Long context

The native 4B reader accepts **32,000 tokens** for shared state plus any one question and **64,000 tokens per request**, with the shared state counted once. The test below uses synthetic coding and company decisions. Input sizes and answer counts differ by fixture. Latency is measured for the full loopback HTTP request on one NVIDIA T4.

![4B long-context result table. The reader got 18 of 36 long development cases right and 3 of 5 answers in the full 64,000-token request.](../assets/long-context.png)

The 4B reader answered both versions correctly in **3 of 18** development pairs where a decisive fact changed. That is the relevant test for an agent deciding whether a recent event changes the next action.

### Speed after editing a long log

The next experiment measures the 1.5B workflow-attention reader on the same NVIDIA T4 GPU class. The worker rereads the log with exact-state caching or reuses the unchanged text. At 31,000 tokens, the edited log took **16.20 s** with a reread and **0.60 s** with reuse. Both modes returned the old status after the edit.

![Latency after a log edit, comparing a full reread and reuse of unchanged text at 8,192 and 31,000 tokens.](../assets/long-context-cache.png)

## Benchmark records

The published figures summarize the recorded runs. The source repository carries aggregate evidence with run fingerprints. Traces, weights, and datasets are distributed separately. [Aggregate benchmark record](benchmark-evidence.json) · [Laya documentation](https://github.com/NandhaKishorM/laya/blob/main/BENCHMARKS.md) · [Jev model documentation](https://docs.typesafe.ai/models)
