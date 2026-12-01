# Benchmarks

Leaf Ant has two measured configurations with different scopes. The experimental native reader answers general typed questions. The fitted CPU specialist serves four registered workflows under exact schemas. Each comparison below uses the same requests within its row.

| Evaluation | Leaf Ant | Laya | Archived Jev 1.13 |
| --- | ---: | ---: | ---: |
| S1Bench, 3,880 decisions, macro accuracy | 72.01% | 46.81% (Vega) | 76.10% |
| Four workflows, 2,000 decisions | 1,478 | 1,531 (typed specialist) | 1,476 |

The native reader led Vega on 11 of 13 S1Bench subsets. The CPU specialist led the Laya typed specialist on invoice-processing agreement. It trailed on agent traces, customer service, and security incidents. The workflow labels measure agreement with archived reference answers. [Laya project](https://github.com/NandhaKishorM/laya) · [Jev model documentation](https://docs.typesafe.ai/models)

## Multilingual text

The frozen native 4B reader answered 286 of 350 English (en-US) and 273 of 350 German (de-DE) MASSIVE intent cases correctly on S1Bench. Each example asks for an intent label. These results cover two locales and one task. [MASSIVE dataset](https://huggingface.co/datasets/AmazonScience/massive)

## Serving evidence

At a 0.75 server confidence floor, the standalone workflow pilot accepted 342 of 2,000 single-question archived decisions and made six errors. That operating point supports a human-reviewed pilot. Production qualification depends on error rates and automation coverage on the intended customer traffic.

The native reader enforces 32,000 tokens per state–question pair and 64,000 across a request, counting shared state once. In a 36-case long-context development test it got 18 decisions right and answered both sides correctly on 3 of 18 edits that changed the decisive evidence. Median latency was about 57 seconds on one Tesla T4.

Future comparisons need independently reviewed cases, matched coverage, paired error analysis, and hosted latency and cost measurements. Score comparisons record the most-probable level and the rounded expected level separately.
