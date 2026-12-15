# Neuron Community Mapping

**Can the neurons inside a large language model be mapped into functional pathways and cooperative communities?** This project investigates that question by comparing how MLP neurons adapt to different datasets, how relevant they are to task loss, and—next—whether they interact synergistically.

## Abstract

We study the MLP intermediate neurons of `meta-llama/Llama-3.1-8B-Instruct` under eight dataset-specific LoRA adaptations. The experiments first measure the magnitude and direction of each neuron's LoRA-induced parameter updates, then estimate task-specific neuron relevance using gradient-times-activation attribution. These measurements provide complementary views of adaptation and task sensitivity. They are used to identify candidate neuron populations, not to assert that statistically similar neurons form functional groups. The next stage will test neuron-to-neuron relationships through co-activation and ablation synergy, then use coalition-formation methods to identify candidate functional communities. Coalition discovery and causal synergy tests are planned, not yet completed.

## Experimental setup

- **Base model:** [`unsloth/Meta-Llama-3.1-8B-Instruct`](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct)
- **Architecture:** 32 transformer blocks; hidden size 4,096; MLP intermediate width 14,336. This gives 458,752 block-local MLP neuron positions.
- **Adapters:** Eight dataset-specific, 20-step LoRA adapters, stored in [`aedh/llama3.1-instruct-dataset-loras`](https://huggingface.co/aedh/llama3.1-instruct-dataset-loras). The inspected adapters use rank 16 and alpha 32.
- **Training configuration in the notebook:** 4-bit NF4 QLoRA, maximum sequence length 1,024, effective batch size 8, learning rate `2e-4`, and LoRA targets in attention (`q/k/v/o_proj`) and MLP (`gate/up/down_proj`) projections.

The eight adapter/dataset conditions currently present in the Hugging Face repository are:

1. [CodeX-7M-Non-Thinking](https://huggingface.co/datasets/Modotte/CodeX-7M-Non-Thinking)
2. [MathX-5M](https://huggingface.co/datasets/Modotte/MathX-5M)
3. [AutoIF-instruct-61k-with-funcs](https://huggingface.co/datasets/Post-training-Data-Flywheel/AutoIF-instruct-61k-with-funcs)
4. [AM-Thinking-v1-Distilled](https://huggingface.co/datasets/a-m-team/AM-Thinking-v1-Distilled)
5. [text-to-json](https://huggingface.co/datasets/agentlans/text-to-json)
6. [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M)
7. [lmsys-chat-1m](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)
8. [AgentTrove](https://huggingface.co/datasets/open-thoughts/AgentTrove)

**Reproduction note:** `llama3_1_instruct_streaming_lora.ipynb` is configurable. Its currently committed `HF_DATASET_LINKS` cell contains example dataset entries; set that list to the eight datasets above before using the notebook to reproduce this adapter collection.

## Tests and analyses completed

### 1. Dataset-specific LoRA adaptation

**Notebook:** [`llama3_1_instruct_streaming_lora.ipynb`](llama3_1_instruct_streaming_lora.ipynb)

**Idea:** Train a separate adapter for each dataset so that the resulting parameter changes can be compared across data conditions. The notebook streams examples, formats common dataset schemas as Llama 3.1 Instruct conversations, trains for 20 steps, saves adapter metadata, and supports resuming from existing checkpoints. Eight `step20` adapter folders are present in the Hugging Face repository.

### 2. Per-neuron LoRA update magnitude

**Notebook:** [`extract_lora_neuron_changes.ipynb`](extract_lora_neuron_changes.ipynb)

**Idea:** Measure how much each MLP neuron changes under each adapter. The notebook reconstructs the effective LoRA update, including its configured scaling, for `gate_proj`, `up_proj`, and `down_proj`. It records an L2 norm for the neuron's row in the gate/up updates and its column in the down update.

**Recorded result:** Eight adapters were discovered; all three MLP projections were present across all 32 blocks. The notebook produced 458,752 rows (one per block/neuron position) and 26 columns, and its eight structural/data validation checks passed. Missing updates are represented separately from true zero updates.

**Output:** `lora_neuron_changes.csv`, uploaded by the notebook to the Hugging Face adapter repository.

### 3. Cross-dataset direction of LoRA updates

**Notebook:** [`expand_lora_directional_similarity.ipynb`](expand_lora_directional_similarity.ipynb)

**Idea:** Magnitude does not tell us whether two dataset adapters move a neuron's parameters in similar directions. For every neuron position, the notebook computes cosine similarity between the corresponding effective update vectors for each pair of datasets, separately for `gate_proj`, `up_proj`, and `down_proj`. Eight adapters yield 28 dataset pairs and 84 directional-similarity columns.

The notebook retains the original magnitude columns, records undefined zero-norm comparisons as missing, and validates alignment, dimensions, cosine bounds, and preservation of the original data.

**Important distinction:** These cosine scores compare the *same neuron position across two adapters*. They do not compare neuron *i* with neuron *j*, and they are not measures of neuron-to-neuron cooperation.

**Output:** `lora_neuron_changes_directional.csv`, uploaded by the notebook to the Hugging Face adapter repository.

### 4. Task-specific neuron relevance (gradient × activation)

**Notebook:** [`task_relevance_mapping.ipynb`](task_relevance_mapping.ipynb)

**Idea:** Estimate how strongly each MLP intermediate neuron contributes to the task-specific language-model loss. The notebook captures the gated activation entering `down_proj` and computes the absolute product of activation and its gradient with respect to the loss:

\[
R_{\ell,i}(x)=\frac{1}{|T_x|}\sum_{t\in T_x}\left|a_{\ell,t,i}\frac{\partial L(x)}{\partial a_{\ell,t,i}}\right|.
\]

Here, the chat formatter masks non-assistant tokens from the loss; the loss therefore comes from supervised assistant/target tokens. Attribution is averaged over all non-padding input positions (not only the supervised positions). Per-example scores are accumulated for every neuron in every block, with means, standard deviations, standard errors, and example counts retained.

**Recorded result:** The completed run measured all 458,752 neuron positions in each of the eight dataset conditions. Seven datasets used 64 valid evaluation examples each; AgentTrove used 16. The loader prefers validation/test-like splits when available. If it falls back to a training split, it skips an initial section and uses a seeded sample, so the examples are not guaranteed to be strictly held out in every condition.

The notebook also performs a limited attribution sanity check for each adapter: it identifies the highest-attribution neuron on the first example, zeros that neuron's input to `down_proj`, and records the resulting loss change. This is a one-neuron, one-example diagnostic—not a pairwise synergy experiment.

**Outputs:**

- `task_relevance_long.csv` — one row per dataset, block, and neuron;
- `task_relevance_wide.csv` — one row per neuron position, with per-dataset relevance statistics;
- `task_relevance_report.csv` — dataset-level and block-level summaries;
- relevance distributions, block distributions, heatmaps, and cross-dataset comparison plots.

### 5. Exploratory block-level comparison

The task-relevance report identifies the block with the highest mean neuron relevance in each dataset:

| Dataset | Highest-mean-relevance block |
|---|---:|
| CodeX-7M-Non-Thinking | 6 |
| MathX-5M | 10 |
| AutoIF-instruct-61k-with-funcs | 6 |
| AM-Thinking-v1-Distilled | 10 |
| text-to-json | 31 |
| WildChat-4.8M | 7 |
| lmsys-chat-1m | 6 |
| AgentTrove | 6 |

These are descriptive maxima from the current sampled evaluation sets. Raw relevance magnitudes differ across datasets; cross-dataset interpretation should therefore focus on within-dataset ranks and normalized patterns, not direct comparisons of raw scale.

### Current visualizations

![Cross-dataset neuron relevance comparison](cross_dataset_comparison.png)

![Neuron relevance distributions](relevance_distributions.png)

![Block-level relevance distributions](per_block_distributions.png)

![Neuron relevance heatmaps](relevance_heatmaps.png)

## Next stage: coalition discovery (planned)

The completed tests measure **adaptation magnitude**, **adaptation direction across datasets**, and **task-loss relevance**. None establishes that two neurons cooperate. Similar task relevance is not evidence of functional interaction; nor is similarity between two adapters' updates at the same neuron position.

The next experiments will test neuron-to-neuron relationships:

1. **Candidate selection:** use relevance and adaptation measurements to form a candidate set, while retaining matched random/control neurons. Candidate selection prioritizes the investigation; it does not define the coalitions.
2. **Orthogonal-Co-Activation (OCA):** measure co-activation alongside the geometric relationship between neurons' `down_proj` output-weight vectors. In *Hedonic Neurons*, OCA rewards pairs with correlated activations and less-aligned output vectors.
3. **Pairwise Ablation Synergy (PAS):** test whether ablating a pair has a non-additive effect compared with ablating each neuron separately. The published Hedonic Neurons formulation uses a layer-local scalar logit and ablation back to pre-LoRA weights; adapting this valuation to this project's token-level language-model loss will require an explicit, consistently signed definition.
4. **Coalition formation:** use a hedonic-game method such as PAC-Top-Cover to propose groups from pairwise valuations, then compare them with clustering and random-group baselines and validate them through ablation.

**OCA, PAS, and coalition formation have not yet been run in this repository.** They are the planned next stage.

## Scope and limitations

- The adapters are short 20-step experimental adaptations, not fully trained task specialists.
- The neuron-level LoRA magnitude and directional tables cover the three MLP projections. The adapters also contain attention-projection updates, which are not included in these neuron-level tables.
- Gradient × activation is a first-order attribution measure. It prioritizes neurons for investigation but does not, by itself, establish causal necessity or cooperation.
- Evaluation sample counts are modest and unequal for AgentTrove; some dataset conditions may use a seeded training-split fallback rather than a formal held-out split.
- The current study covers Llama 3.1 8B Instruct only. Generalization to other model architectures has not been tested.
- Functional communities should not be claimed until pairwise interaction and coalition validation experiments are complete.

## Notebooks and data locations

| File | Purpose |
|---|---|
| `llama3_1_instruct_streaming_lora.ipynb` | Dataset-specific LoRA adapter preparation |
| `extract_lora_neuron_changes.ipynb` | Effective LoRA update magnitude extraction |
| `expand_lora_directional_similarity.ipynb` | Cross-dataset update-direction cosine similarity |
| `task_relevance_mapping.ipynb` | Gradient × activation task-relevance mapping |

The two LoRA update CSVs are stored in the [Hugging Face adapter repository](https://huggingface.co/aedh/llama3.1-instruct-dataset-loras). The task-relevance CSVs and run metadata are written to the notebook's configured output directory. The figures are committed in this GitHub repository.

## Related literature

1. **Chowdhury, T., Nijasure, A., Zick, Y., & Allan, J. (2026).** [Hedonic Neurons: A Mechanistic Mapping of Latent Coalitions in Transformer MLPs](https://arxiv.org/abs/2509.23684). ICLR 2026. Introduces Orthogonal-Co-Activation (OCA), Pairwise Ablation Synergy (PAS), and PAC-Top-Cover for discovering neuron coalitions.
2. **Leng, Y., & Xiong, D. (2025).** [Towards Understanding Multi-Task Learning (Generalization) of LLMs via Detecting and Exploring Task-Specific Neurons](https://aclanthology.org/2025.coling-main.200/). COLING 2025. Uses gradient attribution, neuron deactivation, and fine-tuning experiments to study task-sensitive neurons and overlap across tasks.
3. **Song, R., He, S., Jiang, S., Xian, Y., Gao, S., Liu, K., & Yu, Z. (2024).** [Does Large Language Model Contain Task-Specific Neurons?](https://aclanthology.org/2024.emnlp-main.403/). EMNLP 2024. Studies task-specific neuron localization using causal gradient variation and neuron inhibition/amplification.
4. **Nijasure, A., Chowdhury, T., & Allan, J. (2025).** [How Relevance Emerges: A Mechanistic Analysis of LoRA Fine-Tuning in Reranking LLMs](https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=1537). Workshop on Explainable Information Retrieval, SIGIR 2025. Examines where LoRA-induced relevance behavior appears in reranking models through layer and projection ablations.
5. **Hu, E. J., et al. (2022).** [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR 2022. Introduces the low-rank adaptation method used to create the dataset-specific adapters.
6. **Ilharco, G., et al. (2023).** [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089). ICLR 2023. Provides a complementary weight-space perspective on task vectors and comparing parameter changes across fine-tuned models.

## License

This repository is released under the [MIT License](LICENSE).
