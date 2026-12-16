# Neuron Community Mapping

**Can the neurons inside a large language model be mapped into reusable, cross-layer computational communities and pathways?** This project investigates that question by combining dataset-conditioned LoRA adaptations, neuron-level attribution, cross-layer co-attribution graphs, and targeted causal interventions.

## Abstract

We study the MLP intermediate neurons of [`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct) under eight dataset-specific LoRA adaptations. We first measure how each adapter changes individual MLP neurons and estimate each neuron's relevance to its dataset's supervised language-model loss. These measurements provide complementary views of adaptation and task sensitivity; neither is treated as proof of cooperation. The central experiment now underway adapts the full-depth neuron-community discovery method of Shilov et al. (2026): prediction-event gradient attribution is used to build cross-layer co-attribution graphs, followed by degree-controlled null models and community detection. We will then characterize candidate communities and test their relationships through co-activation, output geometry, directed input-read measurements, and pairwise ablation. The goal is to discover reusable computational structure without imposing semantic task categories or assuming that neurons with similar individual scores belong to the same functional group.

## Experimental setup

- **Base model:** [`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct), subject to the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/).
- **Architecture:** 32 transformer blocks; hidden size 4,096; MLP intermediate width 14,336. This gives 458,752 block-local MLP neuron positions.
- **Adapters:** Eight dataset-specific, 20-step LoRA adapters. The inspected configurations use rank 16 and alpha 32. Training used 4-bit NF4 QLoRA, maximum sequence length 1,024, effective batch size 8, learning rate `2e-4`, and LoRA targets in attention (`q/k/v/o_proj`) and MLP (`gate/up/down_proj`) projections.
- **Adapter and LoRA-result repository:** [`aedh/llama3.1-instruct-dataset-loras`](https://huggingface.co/aedh/llama3.1-instruct-dataset-loras). This repository contains the adapter folders and the LoRA magnitude/directional result tables described below.

The eight adapter/dataset conditions are:

| Dataset | Focus | Dataset card / licence |
|---|---|---|
| CodeX-7M-Non-Thinking | Direct coding solutions | [Hugging Face](https://huggingface.co/datasets/Modotte/CodeX-7M-Non-Thinking) · Apache-2.0 |
| MathX-5M | Mathematical reasoning | [Hugging Face](https://huggingface.co/datasets/Modotte/MathX-5M) · Apache-2.0 |
| AutoIF-instruct-61k-with-funcs | Constraint-based instruction following with evaluation functions | [Hugging Face](https://huggingface.co/datasets/Post-training-Data-Flywheel/AutoIF-instruct-61k-with-funcs) · No licence declared in this variant's current card |
| AM-Thinking-v1-Distilled | Distilled reasoning, code, science, and instruction-following responses | [Hugging Face](https://huggingface.co/datasets/a-m-team/AM-Thinking-v1-Distilled) · Research-only / non-commercial restriction in card; no SPDX licence label |
| text-to-json | Document-to-structured-JSON extraction | [Hugging Face](https://huggingface.co/datasets/agentlans/text-to-json) · CC BY 4.0 metadata |
| WildChat-4.8M | Real-world ChatGPT conversations | [Hugging Face](https://huggingface.co/datasets/allenai/WildChat-4.8M) · ODC-BY |
| LMSYS-Chat-1M | Real-world conversations with multiple LLMs | [Hugging Face](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) · Custom click-through dataset agreement |
| AgentTrove | Agentic interaction traces across tools and tasks | [Hugging Face](https://huggingface.co/datasets/open-thoughts/AgentTrove) · Apache-2.0 metadata |

**Dataset licensing and provenance note.** Licence labels above reflect the dataset repositories' current metadata/cards, checked 16 December 2026. A missing standard licence label is not permission to assume a licence. In particular, the `AutoIF-instruct-61k-with-funcs` card does not declare a licence; the related `AutoIF-instruct-61k` repository is labelled Apache-2.0, but that label is not silently transferred to this variant. The AM-Thinking distilled card states research-only use and prohibits commercial or harmful applications, despite lacking a standard SPDX label. LMSYS-Chat-1M requires acceptance of its own agreement; read that agreement rather than treating it as an ordinary open dataset. CodeX, MathX, and AgentTrove describe multi-source inputs, so users should also review the upstream source terms where applicable. A repository-level metadata label does not by itself establish that every embedded third-party item is independently redistributable. The project repository's MIT licence does not replace the model or dataset terms.

## Tests and analyses conducted

### 1. Dataset-specific LoRA adaptation

**Notebook:** [`llama3_1_instruct_streaming_lora.ipynb`](llama3_1_instruct_streaming_lora.ipynb)

**Idea:** Train a separate adapter for each dataset so that the resulting parameter changes can be compared across data conditions. The notebook streams examples, formats supported dataset schemas as Llama 3.1 Instruct conversations, trains for 20 steps, saves adapter metadata, and supports resuming from checkpoints. Eight `step20` adapter folders are present in the Hugging Face repository.

### 2. Per-neuron LoRA update magnitude

**Notebook:** [`extract_lora_neuron_changes.ipynb`](extract_lora_neuron_changes.ipynb)

**Idea:** Measure how much each MLP neuron changes under each adapter. The notebook reconstructs the effective LoRA update, including configured scaling, for `gate_proj`, `up_proj`, and `down_proj`. It records an L2 norm for the neuron's row in the gate/up updates and its column in the down update.

**Recorded result:** Eight adapters were discovered; all three MLP projections were present across all 32 blocks. The notebook produced 458,752 rows (one per block/neuron position) and 26 columns, and its eight structural/data validation checks passed. Missing updates are represented separately from true zero updates.

**Output:** [`lora_neuron_changes.csv`](https://huggingface.co/aedh/llama3.1-instruct-dataset-loras/blob/main/lora_neuron_changes.csv).

### 3. Cross-dataset direction of LoRA updates

**Notebook:** [`expand_lora_directional_similarity.ipynb`](expand_lora_directional_similarity.ipynb)

**Idea:** Magnitude does not tell us whether two dataset adapters move a neuron's parameters in similar directions. For every neuron position, the notebook computes cosine similarity between the corresponding effective update vectors for each pair of datasets, separately for `gate_proj`, `up_proj`, and `down_proj`. Eight adapters yield 28 dataset pairs and 84 directional-similarity columns.

**Important distinction:** These cosine scores compare the *same neuron position across two adapters*. They do not compare neuron *i* with neuron *j*, and they are not measures of neuron-to-neuron cooperation.

**Output:** [`lora_neuron_changes_directional.csv`](https://huggingface.co/aedh/llama3.1-instruct-dataset-loras/blob/main/lora_neuron_changes_directional.csv).

### 4. Task-specific neuron relevance (gradient × activation)

**Notebook:** [`task_relevance_mapping.ipynb`](task_relevance_mapping.ipynb)

**Idea:** Estimate how strongly each MLP intermediate neuron contributes to the task-specific language-model loss. The notebook captures the gated activation entering `down_proj` and computes the absolute product of activation and its gradient with respect to the supervised loss:

\[
R_{\ell,i}(x)=\frac{1}{|P_x|}\sum_{t\in P_x}\left|a_{\ell,t,i}\frac{\partial L(x)}{\partial a_{\ell,t,i}}\right|.
\]

The chat formatter masks non-assistant tokens from the loss. Attribution is averaged over the notebook's selected input positions, while loss is evaluated only on supervised assistant/target tokens. Per-example scores are accumulated for every neuron in every block, retaining means, standard deviations, standard errors, and example counts.

**Recorded result:** The completed run measured all 458,752 neuron positions in each of the eight dataset conditions. Seven datasets used 64 valid evaluation examples each; AgentTrove used 16. The loader prefers validation/test-like splits when available. If it falls back to a training split, it skips an initial section and uses a seeded sample, so the examples are not guaranteed to be strictly held out in every condition.

The notebook also performs a limited attribution sanity check for each adapter: it identifies the highest-attribution neuron on the first example, zeros that neuron's input to `down_proj`, and records the resulting loss change. This is a one-neuron, one-example diagnostic—not a pairwise synergy experiment.

**Outputs:** `task_relevance_long.csv`, `task_relevance_wide.csv`, `task_relevance_report.csv`, run metadata, and relevance/block plots. These are written to the notebook's configured `OUTPUT_DIR`; the notebook does not automatically upload them to the adapter repository.

### Current in-progress experiment: full-depth adapter-conditioned neuron communities

**Notebook:** `Full_Depth_Adapter_Conditioned_Neuron_Communities.ipynb` (current experiment; results pending)

This experiment adapts the Goodfire neuron-community method to the eight adapter conditions and all 32 transformer blocks. For each prediction event, it computes gradient × activation attribution for the model's top-1 predicted token, selects the top neurons within each block, and creates cross-layer co-attribution graphs from neurons repeatedly selected together. It uses popularity-controlled null models, community detection, adapter-specific graphs, and base-model controls. Existing LoRA magnitude, update-direction, and task-relevance tables are joined only after graph discovery as node/community metadata; they do not define the primary graph edges.

The run is currently in progress. No community counts, community labels, or causal claims should be treated as results until the run finishes and stability checks are examined. The experiment is full-depth: no block is omitted, and relevance or LoRA-derived candidate lists are not used as a hard limit on discovery.

## Roadmap

The roadmap separates statistical association, directed dependency, and causal interaction. These are related but distinct questions.

### Stage 1 — Full-depth community discovery *(in progress)*

- Discover emergent cross-layer neuron communities across all 32 MLP blocks using event-level gradient attribution and co-attribution graphs, following Shilov et al. (2026).
- Keep the eight adapter-conditioned graphs separate and include a base-model control.
- Use degree-preserving null models and community detection; retain resolution and run provenance.
- Assess split-half/sample-size stability and enrich the discovered nodes/communities with LoRA magnitude, cross-adapter update direction, and task relevance.

### Stage 2 — Characterize and compare communities *(after Stage 1)*

- Measure community size, layer span, member-neuron overlap, stability, and adapter specificity.
- Compare corresponding communities across adapters and against base-model communities without forcing exclusive membership or predefining semantic categories.
- Test enrichment against matched random neuron sets, controlling for community size and layer composition.

### Stage 3 — OCA association analysis

- Run same-layer OCA as described in *Hedonic Neurons*, keeping activation correlation and output-vector geometry available for inspection.
- Explore cross-layer OCA separately. Cross-layer pairs are sequential rather than parallel: include a directed input-read measurement for how a later neuron's gate/up computation responds to the earlier neuron's residual-output direction.
- Keep activation association, output geometry, and input-read alignment as separate reported quantities. The paper's same-layer validation does not automatically validate this cross-layer extension.

### Stages 4 and 5 — Pairwise ablation and directed pathways *(run in parallel for cross-layer pairs)*

**Stage 4 — Pairwise Ablation Synergy (PAS)**

- Use the paper's higher-is-better score convention:

  \[
  PAS_{\mathrm{score}}(i,j)=\mathbb{E}_x[s(x)-s_{-i}(x)-s_{-j}(x)+s_{-ij}(x)].
  \]

- Under this convention, positive PAS indicates a super-additive joint effect (synergy); negative PAS indicates a sub-additive joint effect (redundancy/overlap). If the same contrast is written in terms of a higher-is-worse loss, its sign is reversed. The sign convention will be recorded explicitly in all outputs.
- The primary intervention will revert the relevant neuron's adapter-induced parameters to their pre-LoRA values, rather than silently mixing this with full-neuron zeroing. The exact readout and implementation will be checked against the paper/code before scaling the experiment.
- Use identical prompts and target positions in all four conditions, calculate paired per-example contrasts, and report confidence intervals. Cache individual-neuron ablation scores so each additional pair requires only the joint-ablation evaluation.
- Compare candidate pairs with random pairs matched on layer separation and attribution magnitude (and activation frequency where feasible). Fix the ablation type and readout before collecting the main results.

**Stage 5 — Directed pathways and cross-layer dependency**

- Measure whether earlier-neuron output directions are actually read by later neurons through the intervening network, including normalization, attention, and MLP operations.
- Preserve directionality (`earlier → later`) and distinguish direct input-read alignment from broader network-mediated sensitivity.
- Run this analysis alongside cross-layer PAS. A nonzero cross-layer PAS can reflect feed-forward dependence as well as cooperation; PAS alone cannot disentangle the two.

### Stage 6 — Synthesis and coalition validation

- Combine community membership, OCA components, PAS, and directed pathway evidence without collapsing them into a single score prematurely.
- Compare emergent co-attribution communities with coalitions produced by hedonic-game methods such as PAC-Top-Cover.
- Validate candidate groups with larger coalition ablations and held-out examples. Report necessity, sufficiency, and limitations separately.

## Notebooks and data locations

| File | Purpose |
|---|---|
| `llama3_1_instruct_streaming_lora.ipynb` | Dataset-specific LoRA adapter preparation |
| `extract_lora_neuron_changes.ipynb` | Effective LoRA update magnitude extraction |
| `expand_lora_directional_similarity.ipynb` | Cross-dataset update-direction cosine similarity |
| `task_relevance_mapping.ipynb` | Gradient × activation task-relevance mapping |
| `Full_Depth_Adapter_Conditioned_Neuron_Communities.ipynb` | Full-depth adapter-conditioned community discovery (in progress) |

The adapter repository contains the eight adapters and the two LoRA-derived CSVs: [`lora_neuron_changes.csv`](https://huggingface.co/aedh/llama3.1-instruct-dataset-loras/blob/main/lora_neuron_changes.csv) and [`lora_neuron_changes_directional.csv`](https://huggingface.co/aedh/llama3.1-instruct-dataset-loras/blob/main/lora_neuron_changes_directional.csv). Task-relevance outputs are produced in the notebook's configured output directory and should be published separately if a persistent public artifact is desired.

## Related research and dataset citations

### Neuron communities, coalitions, and attribution

1. **Shilov, I., Fel, T., Haklay, T., Bushnaq, L., & Lewis, O. (2026).** [Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models](https://arxiv.org/abs/2611.23112). The full-depth, cross-layer co-attribution and community-discovery method motivating Stage 1.
2. **Chowdhury, T., Nijasure, A., Zick, Y., & Allan, J. (2025).** [Hedonic Neurons: A Mechanistic Mapping of Latent Coalitions in Transformer MLPs](https://arxiv.org/abs/2509.23684). Introduces OCA, PAS, and hedonic-game coalition discovery methods relevant to Stages 3–6.
3. **Leng, Y., & Xiong, D. (2025).** [Towards Understanding Multi-Task Learning (Generalization) of LLMs via Detecting and Exploring Task-Specific Neurons](https://aclanthology.org/2025.coling-main.200/). Uses gradient attribution and neuron interventions to study task-sensitive neurons and overlap across tasks.
4. **Song, R., He, S., Jiang, S., Xian, Y., Gao, S., Liu, K., & Yu, Z. (2024).** [Does Large Language Model Contain Task-Specific Neurons?](https://aclanthology.org/2024.emnlp-main.403/). Studies task-specific neuron localization and neuron inhibition/amplification.
5. **Hu, E. J., et al. (2022).** [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). The parameter-efficient adaptation method used to produce the dataset-specific adapters.
6. **Nijasure, A., Chowdhury, T., & Allan, J. (2025).** [How Relevance Emerges: A Mechanistic Analysis of LoRA Fine-Tuning in Reranking LLMs](https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=1537). A related analysis of LoRA-induced relevance behavior and layer/projection interventions.
7. **Dubey, A., et al. (2024).** [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). Background reference for the Llama 3.1 model family; the applicable model licence is Meta's Llama 3.1 Community License.

### Dataset papers and dataset-provided citations

1. **CodeX-7M-Non-Thinking.** Parvesh Rawal / Modotte (2024), [dataset card and citation](https://huggingface.co/datasets/Modotte/CodeX-7M-Non-Thinking). The card provides a dataset citation stub rather than a separate scholarly paper and acknowledges NVIDIA, Magpie-Align, and Microsoft-related source material.
2. **MathX-5M.** Parvesh Rawal / Modotte (2024), [dataset card and citation](https://huggingface.co/datasets/Modotte/MathX-5M). The card provides a dataset citation stub and acknowledges NVIDIA and OpenR1 source material.
3. **AutoIF-instruct-61k-with-funcs.** **Dong, G., Lu, K., Li, C., Xia, T., Yu, B., Zhou, C., & Zhou, J. (2025).** [Self-play with Execution Feedback: Improving Instruction-following Capabilities of Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/62203a74e233e933b160711e791e1a02-Abstract-Conference.html). ICLR 2025. Cite the AutoIF method; the `with-funcs` derivative's current dataset card does not provide a dataset-specific bibliographic citation or explicit licence.
4. **AM-Thinking-v1-Distilled.** **Tian, X., Ji, Y., Wang, H., Chen, S., Zhao, S., Peng, Y., & Li, X. (2025).** [Not All Correct Answers Are Equal: Why Your Distillation Source Matters](https://arxiv.org/abs/2505.14464). The dataset card requests this citation and states research-only/non-commercial limitations. See also **Ji et al. (2025),** [AM-Thinking-v1: Advancing the Frontier of Reasoning at 32B Scale](https://arxiv.org/abs/2505.08311).
5. **text-to-json.** [Dataset card](https://huggingface.co/datasets/agentlans/text-to-json). The current card body is empty and supplies no associated paper citation; cite the dataset repository directly and retain the CC BY 4.0 metadata and source-document provenance.
6. **WildChat-4.8M.** **Zhao, W., Ren, X., Hessel, J., Cardie, C., Choi, Y., & Deng, Y. (2024).** [WildChat: 1M ChatGPT Interaction Logs in the Wild](https://openreview.net/forum?id=Bl8u7ZRlbM). ICLR 2024. Also see **Deng, Y., Zhao, W., Hessel, J., Ren, X., Cardie, C., & Choi, Y. (2024).** [WildVis: Open Source Visualizer for Million-Scale Chat Logs in the Wild](https://aclanthology.org/2024.emnlp-demo.50/). The current 4.8M card describes a later filtered/updated release and declares ODC-BY.
7. **LMSYS-Chat-1M.** **Zheng, L., Chiang, W.-L., Sheng, Y., Li, T., Zhuang, S., Wu, Z., Zhuang, Y., Li, Z., Lin, Z., Xing, E. P., Gonzalez, J. E., Stoica, I., & Zhang, H. (2023).** [LMSYS-Chat-1M: A Large-Scale Real-World LLM Conversation Dataset](https://arxiv.org/abs/2309.11998). The dataset is governed by the separate agreement linked from its card.
8. **AgentTrove.** **OpenThoughts-Agent Team (2025).** [OpenThoughts-Agent project and dataset citation](https://www.open-thoughts.ai/blog/agent). The current dataset card cites the project page and declares Apache-2.0 metadata; it describes a collection assembled from 219 source datasets.

## Scope and limitations

- The eight adapters are short 20-step experimental adaptations, not fully trained task specialists.
- The neuron-level LoRA magnitude and directional tables cover the three MLP projections. The adapters also contain attention-projection updates, which are not included in these neuron-level tables.
- Gradient × activation is a first-order attribution measure. It prioritizes neurons for investigation but does not, by itself, establish causal necessity or cooperation.
- Task-relevance evaluation sample counts are modest and unequal for AgentTrove; some dataset conditions may use a seeded training-split fallback rather than a formal held-out split.
- Cross-layer OCA and PAS are extensions beyond the original layer-local validation. Cross-layer PAS can mix cooperation with ordinary feed-forward dependence, which is why directed pathway analysis is a parallel requirement.
- The current study covers Llama 3.1 8B Instruct only. Generalization to other model architectures has not been tested.
- Candidate communities and pairwise associations are hypotheses until tested with appropriate controls and held-out causal interventions.

## Repository licence

The code and documentation in this GitHub repository are released under the [MIT License](LICENSE). This does not relicense the Llama model, LoRA adapters, or source datasets; users must comply with each model/dataset's own licence, access agreement, and applicable upstream terms.
