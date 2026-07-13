# When to Create: Project Conception and OLMoE EPMI Phase-0 Experiment Design

> This document has two roles. Part I explains the scientific motivation, conceptual framework, hypotheses, and long-term research program. Part II is the implementation contract for the first frozen-model observational experiment. A code agent should use Part I to understand why each measurement exists and Part II to implement it precisely.

# Part I — Project Conception and Research Program

## A. Project in One Sentence

The project asks whether routing and supervision signals measured before adaptation can diagnose when an already-trained Mixture-of-Experts model needs new experts, rather than merely updating or reallocating capacity among its existing experts.

Working title:

```text
When to Create: Expert Pool Misalignment as a Pre-Adaptation
Diagnostic for MoE Post-Training
```

The central idea is to turn structural expansion from an unconditional design choice into a data-dependent decision supported by a measurable diagnostic.

## B. Intellectual Origin of the Project

This project grows out of earlier mechanistic analysis of MoE routing.

### B.1 From apparent single-expert specialization to causal uncertainty

Early routing experiments on Mixtral-8×7B recorded full router-weight vectors and top-k selections for every token and layer. One striking observation was that digit tokens in mathematical questions became highly concentrated on a particular expert in the last few MoE layers. This initially suggested a “digit expert” hypothesis: perhaps one expert was uniquely responsible for numerical processing.

An inference-time intervention weakened that interpretation. Removing the apparently dominant expert caused only a small performance change, even on prompts selected specifically for concentrated digit routing. The result exposed an important distinction:

```text
Routing concentration is evidence of association, not sufficient evidence of
unique functional responsibility.
```

This negative result motivated a shift away from isolated expert identities toward the joint patterns formed by multiple experts.

### B.2 The committee view

Subsequent work treated the relevant routing unit as an expert committee: a structured distribution over subsets of experts represented by the full router-weight vector, rather than a single top-1 expert. That work examined task-conditioned routing profiles, cross-domain reuse, routing concentration, committee stability, and the functional effect of suppressing groups of experts.

The committee perspective suggests that a large nominal expert pool does not necessarily imply that all of its capacity is independently available for a new target domain. The router may repeatedly reuse a stable core or standing committee, while many experts remain peripheral. A new domain can therefore exert pressure on a limited effective subspace even when the architecture contains many experts in total.

### B.3 From descriptive routing analysis to an adaptation decision

The current project turns that descriptive insight into a prospective post-training question:

```text
Given a pretrained MoE model and a small sample from a target domain, can we
determine whether the existing expert pool can absorb the new supervision signal?
```

This is a stronger and more actionable question than identifying which experts are frequently selected. It asks whether the model's current routing geometry and expert capacity are structurally adequate before an expensive adaptation run begins.

## C. Research Gap

Most MoE post-training work falls into one of two families.

### C.1 Fixed-pool adaptation

Methods such as expert-specialized fine-tuning, routed PEFT, routing-guided LoRA allocation, and MoE-style adapters assume that the existing expert set is sufficient. They ask questions such as:

- Which existing experts should be updated?
- How much rank or adapter capacity should each expert receive?
- How should training data or parameter budget be allocated across the current pool?

These are important questions, but they treat the expert pool itself as fixed.

### C.2 Unconditional structural expansion

Expert-creation and model-extension methods demonstrate that new experts can be inserted into a pretrained MoE. However, creation is usually triggered by the experimental setting—such as a new modality, dense-to-MoE conversion, continual learning, or task extension—rather than by a diagnosis that the current pool is inadequate.

### C.3 Missing decision layer

The missing layer is a pre-adaptation diagnostic that decides between:

```text
Strategy 1: Adapt capacity inside the existing expert pool.
Strategy 2: Expand the structure by creating new experts.
```

The project proposes that this choice should be conditioned on measurable expert-pool misalignment rather than convention.

## D. Core Conceptual Model

Let:

- $M$ be a pretrained MoE language model.
- $D_{target}$ be the target-domain data distribution.
- $D_{cal}$ be a small labeled calibration sample from the target domain.
- $D_{ref}$ be a sample approximating the model's pretraining distribution.
- $M_{fixed}$ be a model adapted without changing the expert set.
- $M_{ECI}$ be a model adapted using expert creation.

The project distinguishes three concepts.

### D.1 Distributional difference

The target data may route differently from pretraining data. This alone does not imply a problem; different routing may reflect healthy specialization.

### D.2 Capacity pressure

Target tokens may collapse onto a small portion of the expert pool. Concentration can indicate that a limited set of experts is carrying a disproportionate share of the target-domain computation.

### D.3 Supervision bottleneck

The heavily used experts may also be associated with the tokens on which the frozen model has high loss. When distributional mismatch, routing concentration, and high-loss concentration co-occur, the case for a structural bottleneck becomes stronger.

No individual signal is treated as proof that a new expert is necessary. The diagnostic is intended as triangulation across complementary signals.

## E. Expert Pool Misalignment Index (EPMI)

EPMI is a pre-adaptation diagnostic computed from the frozen model, $D_{cal}$, and $D_{ref}$. It combines three proposed components.

### E.1 Routing Entropy Drop (RED): capacity concentration

For MoE layer $l$:

\[
RED_l = 1 - \frac{H_l^{target}}{H_l^{ref}}.
\]

RED asks whether the target domain uses a narrower effective set of experts than the reference distribution.

- High positive RED suggests routing concentration or capacity collapse.
- RED near zero suggests comparable routing dispersion.
- Negative RED means the target routing is more diffuse than the reference and must not be silently clipped in raw analysis.

### E.2 Expert Activation Divergence (EAD): structural distribution shift

\[
EAD_l = JSD(P_l^{target}\Vert P_l^{ref}).
\]

EAD asks whether the target and reference distributions allocate routing mass to different experts, even when their entropies are similar.

High EAD means the routing structure differs from the pretraining reference. It does not by itself establish that the existing experts are incapable of learning the target domain.

### E.3 Residual Loss Concentration (RLC): co-location of load and difficulty

\[
RLC_l = Corr(ExpertLoad_l, MeanTokenLoss_l).
\]

RLC asks whether experts receiving greater target-domain load are also associated with higher-loss supervised tokens.

RLC is an associative diagnostic, not a causal attribution of error to an expert. Its purpose is to strengthen or weaken the interpretation of RED and EAD.

### E.4 Composite diagnostic

The proposal conceptually combines the three components:

\[
EPMI = f(RED, EAD, RLC).
\]

Equal-weight averaging is an initial hypothesis, not a settled definition. Phase 0 deliberately preserves the raw components because RED, EAD, and RLC do not naturally share a common numerical range. The final mapping and weighting must be justified empirically.

## F. Main Predictive-Validity Hypothesis

The central outcome is not whether EPMI separates dataset names. It is whether EPMI predicts the relative value of structural expansion.

Define the budget-matched performance difference:

\[
\Delta_{perf}
=
Perf(M_{ECI},D_{test})
-
Perf(M_{fixed},D_{test}).
\]

The main hypothesis is:

\[
EPMI(M,D_{cal}) \uparrow
\quad \Longrightarrow \quad
\Delta_{perf} \uparrow.
\]

In words: when pre-adaptation expert-pool misalignment is higher, expert creation should provide a larger advantage over a budget-matched method that only updates existing capacity.

The project does not require a binary threshold to exist. Two outcomes would both be useful:

1. Threshold-like relationship: expert creation becomes beneficial above an empirically estimated break point.
2. Smooth relationship: the amount or probability of structural expansion should increase continuously with EPMI.

The hypothesis is weakened or falsified if EPMI has no systematic out-of-sample relationship with $\Delta_{perf}$ after controlling for simpler predictors such as calibration loss, sequence length, and maximum expert load.

## G. Expert Creation Intervention (ECI)

In this document and the current proposal, **ECI means Expert Creation Intervention**.

Earlier committee-analysis work used “ECI” to mean **Expert Contribution Index**. That historical name must not be reused in this codebase because it conflicts with the current intervention acronym. If a mean router-contribution statistic is implemented, name it explicitly, for example:

```text
mean_router_contribution
task_conditioned_router_profile
expert_gate_mass
```

Do not name it `ECI`.

### G.1 Layer selection and expert count

The proposed intervention inserts new experts in layers showing the greatest structural mismatch, initially operationalized using high layer-wise EAD. The amount of expansion is intended to scale with concentration pressure such as RED, with a conservative cap on the number of new experts per layer.

The exact layer-selection and expert-count policy must eventually be specified as a deterministic algorithm and separated from the experiment testing EPMI's predictive validity.

### G.2 Expert initialization strategies

Three strategies are proposed.

#### Cold initialization

Initialize the new expert randomly. This tests whether structural expansion alone helps without inheriting an existing expert's representation.

#### Cloned initialization

Copy a highly loaded existing expert and add a controlled perturbation. This provides a well-conditioned starting point while allowing the new expert to diverge and specialize.

#### Residual initialization

Initialize or briefly pretrain the new expert to model supervision residuals that the existing model currently handles poorly. This is conceptually linked to high RLC conditions.

Residual initialization requires a precise local training target. A later implementation must define what “residual” means at an intermediate MoE layer and how the target is obtained; the phrase alone is not an executable specification.

### G.3 Router onboarding

A new expert is useful only if the router discovers it. The proposal therefore includes a two-stage onboarding process:

1. Router warm-up: freeze the original model and train the new expert plus router extension for a short period, encouraging high-loss target tokens to explore the new expert.
2. Joint adaptation: train the permitted parameters with a higher learning rate for new capacity and a lower learning rate for original capacity.

The onboarding mechanism must avoid two failure modes:

- Expert starvation: the new expert receives almost no tokens.
- Premature domination: the new expert receives too many tokens before learning a useful function.

### G.4 Proposed training objective

The eventual intervention is expected to combine:

\[
\mathcal{L}_{total}
=
\mathcal{L}_{task}
+
\lambda_{spec}\mathcal{L}_{spec}
+
\lambda_{route}\mathcal{L}_{route}.
\]

- $\mathcal{L}_{task}$ is the downstream supervised objective.
- $\mathcal{L}_{spec}$ encourages the new expert to develop a non-redundant specialization.
- $\mathcal{L}_{route}$ limits destructive drift in routing on reference-distribution data.

These objectives belong to later phases and must not be introduced into Phase 0.

## H. Full Research Program

### Phase 0 — Measurement construction and smoke validation

Use frozen OLMoE on GSM8K, MedMCQA, ARC-Challenge, and MMLU to implement routing/loss collection and inspect the raw RED, EAD, and RLC components. This is the experiment specified in Part II.

Primary question:

```text
Can the proposed quantities be computed correctly and reproducibly, and do
they contain nontrivial structure beyond simple loss and load statistics?
```

### Phase 1 — Diagnostic validation

Validate measurement stability, calibration-size sensitivity, reference-corpus sensitivity, component redundancy, and robustness to prompt/answer format. Determine whether the metric definition requires revision before using it predictively.

### Phase 2 — Predictive validity

Across many experimental conditions, independently measure:

- Pre-adaptation diagnostic features.
- Performance gain of expert creation over budget-matched fixed-pool adaptation.

The primary result is a scatter plot and statistical model relating EPMI to $\Delta_{perf}$, with Pearson/Spearman correlations, confidence intervals, and out-of-sample validation. If the shape appears segmented, estimate a break point; otherwise model it continuously.

### Phase 3 — Intervention ablations

Study:

- RED/EAD/RLC component ablations.
- Cold versus cloned versus residual initialization.
- Onboarding versus no onboarding.
- Fixed layer/count policies versus EPMI-guided policies.
- Threshold sensitivity only after a proper validation split exists.

### Phase 4 — Cross-architecture generalization

Test whether findings transfer beyond OLMoE, initially to Qwen3-30B-A3B or another open MoE family with a different routing design.

### Phase 5 — Mechanistic analysis

Analyze:

- Routing entropy trajectories during adaptation.
- New-expert utilization curves.
- Expert-output or hidden-state similarity.
- Residual-stream drift on reference data.
- Expert starvation and premature-domination failures.
- General-capability preservation and forgetting.

## I. Why Phase 0 Comes First

The complete project depends on the diagnostic being a valid measurement instrument. If the raw metrics are unstable, dominated by formatting, or mathematically incompatible, a large expert-creation study would be difficult to interpret.

Phase 0 therefore isolates measurement construction from intervention. It should determine:

1. Whether router outputs are being extracted and normalized correctly.
2. Whether the same measurement is reproducible across batches and calibration draws.
3. Whether domain/task patterns survive prompt-length and reference-corpus controls.
4. Whether RLC remains meaningful under short MCQ answers and longer GSM8K solutions.
5. Whether MMLU aggregation hides subject-level routing patterns.
6. Whether RED/EAD/RLC add information beyond answer NLL and elementary load statistics.

Phase 0 cannot establish that a new expert is needed. It only determines whether the proposed diagnostic signals are reliable enough to justify the later causal and predictive experiments.

## J. Intended Scientific Contributions

If successful, the project contributes:

1. A pre-adaptation diagnostic for structural adequacy of an MoE expert pool.
2. An empirical test of whether routing/loss signals predict the value of expert creation.
3. A conditional expert-creation policy rather than unconditional architectural expansion.
4. Mechanistic evidence about how routing concentration, distribution shift, and supervision difficulty interact during post-training.
5. A reframing of MoE adaptation from “which existing experts should be updated?” to “when should the expert pool itself grow?”

The project should remain scientifically useful under weaker outcomes:

- If one component consistently outperforms the composite, the contribution can focus on that component.
- If the relationship is smooth rather than thresholded, EPMI can be treated as a continuous allocation signal.
- If the diagnostic fails, the negative result identifies limits of pre-adaptation routing statistics and establishes a benchmark for future diagnostics.

## K. Critical Scientific Guardrails

The code and analysis should preserve the following distinctions.

### K.1 Routing difference is not necessarily misalignment

A target domain should route differently if experts are specialized. High EAD may represent appropriate specialization rather than structural inadequacy.

### K.2 Concentration is not necessarily overload

Low entropy can be efficient and correct. It becomes more concerning when paired with high loss, capacity constraints, instability, or poor adaptation outcomes.

### K.3 RLC is not causal attribution

Token loss is produced by the whole network. Associating a token's loss with experts selected in one layer does not establish that those experts caused the error.

### K.4 Dataset identity can confound predictive validity

A correlation across GSM8K, MedMCQA, ARC, and MMLU may merely recover dataset difficulty or domain identity. Later analysis must use controlled variation, hierarchical statistics, and held-out conditions.

### K.5 Diagnostic and intervention must be separated

If EPMI determines whether, where, how many, and how to initialize new experts, then using the same conditions to claim that EPMI predicts the success of that intervention risks circularity. Predictive validity should first be tested with a fixed intervention policy, followed by a separate test of EPMI-guided allocation.

### K.6 Parameter matching alone is incomplete

Later ECI comparisons should report trainable parameters, total parameters, active parameters per token, training FLOPs, inference FLOPs, memory, latency, and wall-clock cost where possible.

### K.7 Reference data is part of the metric definition

RED and EAD depend on the selected approximation to the pretraining distribution. Reference-corpus choice and length matching are mandatory sensitivity analyses, not optional implementation details.

### K.8 Composite scaling is unresolved

Raw RED, base-2 JSD, and correlation-based RLC have different ranges and interpretations. The code must retain raw components and must not embed an arbitrary 0.4 threshold as ground truth.

# Part II — Phase-0 Frozen-Model Experimental Specification

## 1. Purpose

This document specifies the first observational experiment for the Expert Pool Misalignment Index (EPMI) project. The experiment uses a frozen OLMoE base model to collect routing and token-loss statistics on four target datasets:

1. GSM8K: mathematical reasoning, open-ended question answering.
2. MedMCQA: medical knowledge, multiple-choice question answering.
3. ARC-Challenge: grade-school science reasoning, multiple-choice question answering.
4. MMLU: broad academic and professional knowledge, multiple-choice question answering.

The immediate goal is to determine whether the proposed diagnostic components—Routing Entropy Drop (RED), Expert Activation Divergence (EAD), and Residual Loss Concentration (RLC)—are measurable, stable, and meaningfully different across datasets and model layers.

This is a measurement and validation phase. It is not yet an experiment on expert creation, fine-tuning, or downstream performance improvement.

## 2. Phase-0 Research Questions

The implementation and analysis should answer the following questions:

1. Do the four datasets induce different expert-routing distributions in frozen OLMoE?
2. In which MoE layers are the differences largest?
3. Are RED, EAD, and RLC stable across independent calibration samples?
4. Do hard top-k routing and soft router-probability measurements give consistent conclusions?
5. Are the observed differences explained by domain/task content, or by confounds such as sequence length, prompt formatting, answer length, and aggregation across heterogeneous subjects?
6. Do the three proposed sub-metrics correlate with each other, or do they capture distinct phenomena?
7. Are the proposed metrics more informative than simpler diagnostic baselines such as answer NLL, maximum expert load, normalized routing entropy, and load coefficient of variation?

## 3. Non-Goals

Phase 0 does not include:

- Fine-tuning OLMoE.
- Creating or initializing new experts.
- Modifying the router.
- Selecting a final EPMI decision threshold.
- Claiming that a high diagnostic score causally implies that new experts are needed.
- Comparing ECI against SFT, LoRA, ESFT, PERFT, or other adaptation methods.
- Treating a preliminary composite EPMI value as a validated scientific result.

## 4. Fixed Model Configuration

Use the base pretrained checkpoint:

```text
allenai/OLMoE-1B-7B-0924
```

Do not use the SFT or Instruct checkpoint in the main Phase-0 experiment. The purpose is to diagnose the pretrained expert pool before target-task adaptation.

Expected architecture properties must be asserted after loading:

```text
num_hidden_layers = 16
num_experts = 64
num_experts_per_tok = 8
```

Recommended inference configuration:

```yaml
model_name: allenai/OLMoE-1B-7B-0924
revision: main
dtype: bfloat16
quantization: null
device_map: auto
attn_implementation: sdpa
max_length: 512
output_router_logits: true
use_cache: false
model_eval_mode: true
gradient_enabled: false
```

Do not use 4-bit or 8-bit quantization in the primary measurement run. Quantization can change router logits near top-k decision boundaries and would add an unnecessary source of variation.

The exact versions of Python, PyTorch, Transformers, Datasets, CUDA, and the model revision/commit must be recorded in the run manifest.

## 5. Dataset Configuration

### 5.1 Common sampling policy

For every target dataset:

- Calibration sample size per draw: 512 examples.
- Sampling seeds: `42, 43, 44, 45, 46`.
- Sample without replacement whenever the split has at least 512 examples.
- Preserve the sampled example IDs or source indices.
- Cache the normalized examples so repeated runs use identical text.
- Do not sample from the final evaluation/test split when an adequate train or validation split exists.

The five draws are measurement replicates. They are not five model-training seeds.

### 5.2 Dataset table

| Dataset key | Hugging Face dataset | Configuration | Split | Sampling |
|---|---|---|---|---|
| `gsm8k` | `openai/gsm8k` | `main` | `train` | Uniform random |
| `medmcqa` | `openlifescienceai/medmcqa` | default | `train` | Stratified by `subject_name` |
| `arc_challenge` | `allenai/ai2_arc` | `ARC-Challenge` | `train` | Uniform random |
| `mmlu` | `cais/mmlu` | `all` | `validation` | Stratified by `subject` |

ARC-Easy may be added later as a separate dataset key, but it must not be mixed into ARC-Challenge in the main run.

### 5.3 Canonical normalized example schema

Every dataset adapter must produce the same internal schema:

```python
{
    "dataset": str,
    "subset": str | None,
    "example_id": str,
    "question": str,
    "choices": list[dict] | None,  # [{"label": "A", "text": "..."}, ...]
    "correct_label": str | None,  # A/B/C/D/... for MCQ
    "short_answer": str,
    "full_answer": str | None,
    "subject": str | None,
    "topic": str | None,
    "raw_source_index": int | str,
}
```

Normalization must be deterministic and unit-tested.

### 5.4 GSM8K adapter

Source fields:

```text
question
answer
```

Rules:

- `question` is copied after whitespace normalization only.
- `full_answer` is the complete source answer, including the reasoning trace.
- `short_answer` is the text following the final `####` delimiter, stripped of surrounding whitespace.
- Preserve the raw answer in cached normalized data.
- If `####` is missing, raise or explicitly mark the example invalid; do not silently guess.

GSM8K must support two RLC answer modes:

```text
short: final numeric answer only
full: full reasoning trace plus final answer
```

The primary cross-dataset comparison uses `short`. The `full` version is a sensitivity analysis because the other datasets primarily provide short MCQ supervision.

### 5.5 MedMCQA adapter

Source fields include:

```text
question, opa, opb, opc, opd, cop, exp, subject_name, topic_name, id
```

Rules:

- Normalize choices as A/B/C/D in the order `opa`, `opb`, `opc`, `opd`.
- `cop` is 1-based: 1→A, 2→B, 3→C, 4→D.
- `correct_label` and `short_answer` are the normalized letter.
- `full_answer` may be stored as the expert explanation `exp`, but it is not used in the primary cross-dataset RLC calculation.
- `subject = subject_name`.
- `topic = topic_name`.
- Stratified sampling should approximately preserve subject proportions while ensuring deterministic allocation and exactly 512 examples.

### 5.6 ARC-Challenge adapter

Source fields include:

```text
id, question, choices.label, choices.text, answerKey
```

ARC labels are not guaranteed to use the same representation in every example. They may be letters or numeric strings.

Rules:

1. Zip the original choice labels and texts in their given order.
2. Find the position whose original label equals `answerKey`.
3. Remap positions to canonical labels A, B, C, D, E, ...
4. Set `correct_label` to the canonical label at the matched position.
5. Never assume that `answerKey` is already a canonical A-D label.
6. Assert that exactly one source choice matches `answerKey`.

### 5.7 MMLU adapter

Source fields include:

```text
question, choices, answer, subject
```

Rules:

- Choices are positionally mapped to A/B/C/D.
- `answer` is a zero-based integer class index: 0→A, 1→B, 2→C, 3→D.
- `subject` must be retained.
- Sampling must be stratified by subject.
- Results must be reported both over all sampled MMLU examples and per subject.

The overall MMLU routing distribution can conceal subject-specific specialization: different subjects may activate different experts, making their aggregate appear artificially diffuse. Therefore, the per-subject analysis is mandatory.

## 6. Canonical Text Formatting

The base model should receive plain text, not a chat template.

### 6.1 MCQ prompt

```text
Question: {question}
A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}
Answer: {answer}
```

If an example contains a different number of choices, continue alphabetically and preserve the original order.

### 6.2 GSM8K prompt

```text
Question: {question}
Answer: {answer}
```

### 6.3 Formatting constraints

- Do not include dataset names in the prompt.
- Do not include MMLU subject or MedMCQA subject/topic in the main prompt.
- Do not include few-shot demonstrations.
- Do not use an instruction such as “Think step by step” in the main run.
- Normalize line endings to `\n`.
- Do not lowercase source content.
- Do not remove punctuation or mathematical symbols.
- Record the exact rendered prompt string for at least the first 10 examples of every dataset/seed as a debugging artifact.

## 7. Tokenization and Masks

### 7.1 Required masks

For every tokenized sequence, construct:

```text
attention_mask
template_mask
prompt_content_mask
answer_mask
content_mask = prompt_content_mask OR answer_mask
special_token_mask
```

Definitions:

- `template_mask`: fixed text such as `Question:`, option labels, and `Answer:`.
- `prompt_content_mask`: question text and choice text, excluding the fixed template.
- `answer_mask`: gold answer tokens.
- `content_mask`: prompt content plus answer content.
- Padding and special tokens must not belong to any metric mask.

Primary metric masks:

| Metric | Primary token mask |
|---|---|
| Routing entropy | `prompt_content_mask` |
| RED | `prompt_content_mask` |
| EAD | `prompt_content_mask` |
| RLC | causally shifted `answer_mask` |
| Answer NLL | causally shifted `answer_mask` |

Also compute `prompt_all` and `all_content` sensitivity variants when practical.

### 7.2 Reliable mask construction

Preferred approach:

1. Build the final complete string while retaining character spans for each semantic segment.
2. Use a fast tokenizer with `return_offsets_mapping=True`.
3. Convert character spans into token masks.
4. Validate that decoded masked spans correspond to the intended content.

Fallback approach if offset mapping is unavailable:

1. Tokenize the complete sequence.
2. Tokenize the exact prompt prefix separately.
3. Verify that the prompt token IDs are an exact prefix of the complete token IDs.
4. Derive the answer boundary from the verified prefix length.
5. Add explicit tests around whitespace at the prompt/answer boundary.

Do not silently infer the answer boundary from string length.

### 7.3 Truncation

- Maximum sequence length: 512 tokens in the main run.
- Use right padding.
- If truncation is required, preserve the complete answer whenever possible.
- Prefer truncating prompt content from the left only after recording a truncation flag.
- Report truncation rate separately for each dataset.
- If more than 1% of a dataset’s examples are truncated, also run a sensitivity configuration with a larger maximum length.

## 8. Reference Routing Distribution

RED and EAD require a reference distribution approximating the OLMoE pretraining distribution.

Primary source:

```text
allenai/OLMoE-mix-0924
```

### 8.1 Global reference

- Sample 1,024 reference documents/windows using a fixed seed.
- Cache the exact sample IDs and processed text.
- Use the same cached reference statistics for every target dataset and every target sampling seed.
- Split long documents into deterministic token windows with a maximum length of 512.
- Use all non-padding, non-special content tokens for reference routing statistics.

### 8.2 Length-matched reference sensitivity analysis

Routing statistics may depend on sequence length. Therefore, compute an additional reference for each target dataset by sampling or cropping reference windows so that the token-length distribution approximately matches that target dataset.

Report both:

```text
metric_reference = global
metric_reference = length_matched
```

The global reference is primary. Length-matched results determine whether the main conclusions are confounded by sequence length.

### 8.3 Reference invariants

- The reference model checkpoint must be identical to the target model checkpoint.
- Reference statistics must never be recomputed with a different random sample without changing the run ID.
- The fixed reference sample must be used across all datasets for direct comparison.
- Save the reference per-layer/per-expert routing distributions, not only their entropies.

## 9. Forward-Pass Collection Pipeline

Use `model.eval()` and `torch.inference_mode()`.

The model call must request:

```python
outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    output_router_logits=True,
    use_cache=False,
    return_dict=True,
)
```

Expected outputs:

- Language-model logits with shape `[batch, sequence, vocabulary]`.
- A tuple of router tensors, one per MoE layer.
- Each router tensor must be normalized to an internal shape `[batch, sequence, num_experts]` regardless of the exact library-returned shape.

All metric accumulation must be performed in float32 or float64, even when model inference uses bfloat16.

Do not store all vocabulary logits or all raw router logits for the complete experiment. Accumulate sufficient statistics online and optionally save a small debug batch.

## 10. Notation

Let:

- (L): number of MoE layers; expected (L=16).
- (E): number of experts per layer; expected (E=64).
- (k): experts selected per token; expected (k=8).
- (T_D): valid target tokens selected by the metric mask for dataset (D).
- (z_{l,t,e}): router logit for expert (e), layer (l), token position (t).
- (p_{l,t,e}): full router probability before top-k selection.
- (S_{l,t}): set of top-k selected experts for token (t) at layer (l).
- ℓ_t: causal language-model loss for the gold token predicted at position (t).

Unless otherwise stated, distributions are computed separately for each layer.

## 11. Router Probabilities and Top-k Selection

Treat the returned router values as raw logits unless the exact pinned Transformers implementation proves otherwise. Convert to probabilities in float32:


\[
p_{l,t,e}
=
\frac{\exp(z_{l,t,e})}{\sum_{j=1}^{E}\exp(z_{l,t,j})}.
\]

Then compute:

\[
S_{l,t}=\operatorname{TopK}_e(p_{l,t,e}, k).
\]

Required runtime checks:

- All probabilities are finite and non-negative.
- Probability sums are approximately one for every valid token.
- Exactly (k) unique experts are selected per valid token.
- The selected indices match `topk` on the original logits.

The implementation should explicitly document whether the installed Transformers version returns pre-softmax logits or post-softmax probabilities. Do not apply softmax twice.

## 12. Expert Activation Distributions

### 12.1 Hard top-k distribution

For dataset (D), layer (l), expert (e):

\[
C^{\mathrm{hard}}_{D,l,e}
=
\sum_{t\in T_D}
\mathbf{1}[e\in S_{l,t}].
\]

Normalize over all selected expert assignments:

\[
P^{\mathrm{hard}}_{D,l,e}
=
\frac{C^{\mathrm{hard}}_{D,l,e}}
{\sum_{j=1}^{E}C^{\mathrm{hard}}_{D,l,j}}.
\]

The denominator should equal (k|T_D|).

### 12.2 Soft probability-mass distribution

\[
C^{\mathrm{soft}}_{D,l,e}
=
\sum_{t\in T_D} p_{l,t,e},
\]

\[
P^{\mathrm{soft}}_{D,l,e}
=
\frac{C^{\mathrm{soft}}_{D,l,e}}
{\sum_{j=1}^{E}C^{\mathrm{soft}}_{D,l,j}}.
\]

The hard distribution is primary because it measures actual top-k expert selection. The soft distribution is a sensitivity measure that retains information about near-boundary router preferences.

## 13. Basic Routing Diagnostics

Compute the following for both hard and soft distributions when meaningful.

### 13.1 Routing entropy

\[
H(P)=-\sum_{e=1}^{E}P_e\log P_e.
\]

Use the convention (0\log 0=0).

### 13.2 Normalized routing entropy

\[
H_{\mathrm{norm}}(P)=\frac{H(P)}{\log E}.
\]

This lies in [0,1]:

- 1 indicates a uniform expert distribution.
- 0 indicates all mass on one expert.

### 13.3 Effective number of experts

\[
N_{\mathrm{eff}}(P)=\exp(H(P)).
\]

This gives an intuitive estimate of how many equally used experts would yield the observed entropy.

### 13.4 Maximum expert load

\[
\operatorname{MaxLoad}(P)=\max_e P_e.
\]

### 13.5 Load coefficient of variation

For raw expert assignment counts (C_e):

\[
CV_{\mathrm{load}}
=
\frac{\operatorname{Std}(C_1,\ldots,C_E)}
{\operatorname{Mean}(C_1,\ldots,C_E)}.
\]

### 13.6 Load Gini coefficient

Compute the standard Gini coefficient over non-negative expert counts. The implementation must return 0 for perfectly equal loads and approach 1 for extreme concentration.

### 13.7 Top-m load

Report cumulative load on the most active experts:

```text
top_1_load
top_5_load
top_10_load
```

These simple diagnostics are required baselines for evaluating whether RED/EAD provide additional information.

## 14. Routing Entropy Drop (RED)

### 14.1 Per-layer raw RED

For target dataset (D) and reference set (R):

\[
RED_{D,l}^{\mathrm{raw}}
=
1-
\frac{H_{D,l}}
{H_{R,l}+\epsilon}.
\]

Use:

```text
epsilon = 1e-12
```

Primary entropies should be computed from the hard routing distributions. Also report a soft-routing RED.

Interpretation:

- Positive RED: target routing is more concentrated than reference routing.
- RED near zero: target and reference have similar routing entropy.
- Negative RED: target routing is more diffuse than reference routing.

Raw RED is not guaranteed to lie in [0,1]. Negative values must be preserved in raw outputs.

### 14.2 Clipped RED for exploratory composite scores

\[
RED_{D,l}^{\mathrm{clip}}
=
\min(1,\max(0,RED_{D,l}^{\mathrm{raw}})).
\]

Clipped RED may be used only for exploratory composite indices. It must not replace raw RED in the per-layer outputs.

### 14.3 Layer aggregation

Let:

\[
K=\left\lceil \frac{L}{3}\right\rceil.
\]

For OLMoE with (L=16), use (K=6).

Aggregate RED as the mean of the six layers with the highest raw RED:

\[
RED_D^{\mathrm{topK}}
=
\frac{1}{K}
\sum_{l\in \operatorname{TopKLayers}(RED_{D,l}^{\mathrm{raw}})}
RED_{D,l}^{\mathrm{raw}}.
\]

Also report:

```text
red_all_layer_mean
red_top6_mean
red_max
red_layer_argmax
```

Store the selected layer IDs. Never discard the complete per-layer curve.

## 15. Expert Activation Divergence (EAD)

EAD compares the target and reference expert activation distributions and can distinguish two distributions with similar entropy but different active experts.

### 15.1 Jensen-Shannon divergence

For target distribution (P) and reference distribution (Q):

\[
M=\frac{P+Q}{2},
\]

\[
JSD_2(P\Vert Q)
=
\frac{1}{2}KL_2(P\Vert M)
+
\frac{1}{2}KL_2(Q\Vert M).
\]

Use base-2 logarithms:

\[
KL_2(P\Vert M)
=
\sum_e P_e\log_2\frac{P_e}{M_e}.
\]

With base-2 logs, JSD is bounded in [0,1].

Handle zero probabilities using masked terms rather than adding a large smoothing constant. A tiny numerical epsilon may be used only to prevent invalid division/log operations.

Compute:

```text
ead_hard_global_ref
ead_soft_global_ref
ead_hard_length_matched_ref
ead_soft_length_matched_ref
```

### 15.2 Depth-weighted aggregation

For one-indexed layers (l=1,\ldots,L), define:

\[
w_l=\frac{l}{\sum_{j=1}^{L}j}.
\]

Then:

\[
EAD_D^{\mathrm{depth}}
=
\sum_{l=1}^{L} w_l EAD_{D,l}.
\]

Also report the unweighted mean because the assumption that later layers should receive greater weight is not yet empirically validated:

```text
ead_depth_weighted
ead_all_layer_mean
ead_max
ead_layer_argmax
```

## 16. Token-Level Causal Language-Model Loss

RLC requires unreduced token-level loss.

For model logits `logits[:, t, :]`, the causal target is `input_ids[:, t+1]`:

```python
shift_logits = logits[:, :-1, :]
shift_labels = input_ids[:, 1:]
token_loss = cross_entropy(
    shift_logits.float().reshape(-1, vocab_size),
    shift_labels.reshape(-1),
    reduction="none",
).reshape(batch_size, sequence_length - 1)
```

The loss mask must also be shifted:

```python
shift_answer_mask = answer_mask[:, 1:]
shift_attention_mask = attention_mask[:, 1:]
valid_loss_mask = shift_answer_mask & shift_attention_mask
```

### 16.1 Mandatory causal alignment

The loss for gold token at original sequence position (i) is predicted by model/router position (i-1). Therefore:

```text
loss for token i  ↔  router selection at position i-1
```

In shifted tensor coordinates:

```python
aligned_router = router_probs[:, :-1, :]
aligned_loss = token_loss
aligned_mask = answer_mask[:, 1:]
```

Associating token (i)'s loss with token (i)'s router output is an off-by-one error and must fail a unit test.

### 16.2 Answer NLL

For each example:

\[
NLL_i
=
\frac{\sum_t m_{i,t}\ell_{i,t}}
{\sum_t m_{i,t}},
\]

where (m_{i,t}) is the shifted answer mask.

Report:

```text
mean_answer_nll
median_answer_nll
answer_nll_std
answer_token_count
```

Answer NLL is an important simple baseline. EPMI components should not be assumed useful if they only duplicate model loss.

## 17. Residual Loss Concentration (RLC)

RLC is an association between expert load and the loss of answer tokens routed through each expert. It is not a causal attribution of model errors to a specific expert.

### 17.1 Hard-routing expert load on answer tokens

For layer (l), expert (e):

\[
A_{l,e}^{\mathrm{hard}}
=
\sum_{t\in T_{answer}}
\mathbf{1}[e\in S_{l,t}],
\]

\[
Load_{l,e}^{\mathrm{hard}}
=
\frac{A_{l,e}^{\mathrm{hard}}}
{\sum_j A_{l,j}^{\mathrm{hard}}}.
\]

### 17.2 Hard-routing mean token loss per expert

\[
LossSum_{l,e}^{\mathrm{hard}}
=
\sum_{t\in T_{answer}}
\mathbf{1}[e\in S_{l,t}]\ell_t,
\]

\[
MeanLoss_{l,e}^{\mathrm{hard}}
=
\frac{LossSum_{l,e}^{\mathrm{hard}}}
{A_{l,e}^{\mathrm{hard}}}.
\]

Each answer-token loss contributes to all top-k experts selected for the aligned router position.

### 17.3 Soft-routing load and mean loss

\[
A_{l,e}^{\mathrm{soft}}
=
\sum_{t\in T_{answer}}p_{l,t,e},
\]

\[
MeanLoss_{l,e}^{\mathrm{soft}}
=
\frac{
\sum_{t\in T_{answer}}p_{l,t,e}\ell_t
}{
A_{l,e}^{\mathrm{soft}}
}.
\]

This is a sensitivity statistic; hard-routing RLC remains primary.

### 17.4 Eligible experts

For hard RLC, include only experts satisfying:

```text
hard_assignment_count >= 20
```

Record:

```text
num_valid_experts
num_excluded_experts
min_assignment_count
median_assignment_count
```

If fewer than 10 experts are eligible in a layer, set RLC to missing for that layer and record a warning. Do not impute zero.

For soft RLC, all experts technically receive nonzero mass, but extremely small mass is unreliable. Define eligibility using an effective mass threshold corresponding to at least 20/E-equivalent assignments, and record the exact rule in the manifest.

### 17.5 Pearson RLC

Across eligible experts (e):

\[
RLC_{l}^{\mathrm{Pearson}}
=
Corr_{Pearson}
\left(
Load_{l,e},
MeanLoss_{l,e}
\right).
\]

This is the primary RLC definition corresponding most closely to the proposal.

### 17.6 Spearman RLC

\[
RLC_{l}^{\mathrm{Spearman}}
=
Corr_{Spearman}
\left(
Load_{l,e},
MeanLoss_{l,e}
\right).
\]

Spearman RLC is required as a robustness statistic because the relationship may be monotonic but nonlinear and may contain outlier experts.

### 17.7 Weighted Pearson sensitivity statistic

Also compute a reliability-weighted Pearson correlation using expert assignment count as weight. For weights (w_e=A_{l,e}^{hard}), weighted means are:

\[
\bar{x}_w=\frac{\sum_e w_e x_e}{\sum_e w_e},
\qquad
\bar{y}_w=\frac{\sum_e w_e y_e}{\sum_e w_e},
\]

and:

\[
Corr_w(x,y)
=
\frac{
\sum_e w_e(x_e-\bar{x}_w)(y_e-\bar{y}_w)
}{
\sqrt{
\sum_e w_e(x_e-\bar{x}_w)^2
\sum_e w_e(y_e-\bar{y}_w)^2
}
}.
\]

This statistic reduces the effect of experts whose mean loss is estimated from very few assignments. It is secondary because weighting by load also changes the estimand.

### 17.8 Layer aggregation

For each RLC variant report:

```text
rlc_valid_layer_mean
rlc_valid_layer_median
rlc_max
rlc_layer_argmax
num_valid_layers
```

Do not average missing/invalid layers as zero.

### 17.9 GSM8K RLC variants

Compute separately:

```text
rlc_answer_mode = short
rlc_answer_mode = full
```

The short-answer version is primary for cross-dataset comparison. The full-answer version measures routing/loss behavior under reasoning-trace supervision.

## 18. Exploratory Composite Scores

The proposal’s original sub-metrics are not automatically on a common scale:

- Raw RED can be negative.
- Base-2 JSD EAD is in [0,1].
- RLC correlation is in [-1,1].

Therefore, Phase 0 must not report one composite value as the final validated EPMI.

For exploratory analysis only, compute two candidates.

### 18.1 Positive-bottleneck mapping

\[
RLC^+ = \max(0,RLC).
\]

\[
EPMI_A
=
\frac{
RED^{clip}+EAD+RLC^+
}{3}.
\]

This treats negative RLC as absence of the proposed overload-loss bottleneck.

### 18.2 Symmetric correlation mapping

\[
RLC^{01}=\frac{RLC+1}{2}.
\]

\[
EPMI_B
=
\frac{
RED^{clip}+EAD+RLC^{01}
}{3}.
\]

This preserves the ordering of negative and positive correlations but maps zero correlation to 0.5.

Both must be labeled `exploratory`. If they produce substantially different dataset rankings, the report should emphasize that the composite definition is not yet identified.

Do not apply or validate the proposal’s tentative 0.4 threshold during Phase 0.

## 19. Subject-Level and Subgroup Analysis

### 19.1 MMLU

Mandatory outputs:

- Overall distribution obtained by pooling all sampled tokens.
- Metric computed separately for every subject with sufficient samples.
- Macro-average across subject-level metrics.
- Distribution of subject-level metrics.

Do not treat the metric of the pooled distribution as mathematically equivalent to the macro-average of subject metrics.

### 19.2 MedMCQA

Mandatory outputs:

- Overall pooled metrics.
- Per-`subject_name` metrics where sample size is adequate.
- Subject macro-average.
- Optional per-topic metrics for topics with enough examples.

### 19.3 Minimum subgroup sample size

Default:

```text
min_examples_per_subgroup = 20
```

Subgroups below this threshold should remain in raw data but should be excluded from standalone correlation claims.

## 20. Stability Analysis

For each dataset and aggregate metric, report across the five sampling seeds:

```text
mean
standard deviation
minimum
maximum
95% bootstrap confidence interval
```

Coefficient of variation may be reported only when the absolute mean is sufficiently far from zero, for example:

```text
abs(mean) >= 0.05
```

Otherwise, CV is unstable and should be marked not applicable.

Required stability outputs:

- Per-layer metric mean and standard deviation across seeds.
- Aggregate metric mean and standard deviation across seeds.
- Dataset ranking consistency across seeds.
- Pairwise rank correlation of layer profiles across seeds.
- Fraction of layers whose metric sign is consistent across all seeds.

The fixed reference sample must be held constant while target calibration draws vary.

## 21. Per-Example Sufficient Statistics

To support bootstrap confidence intervals without repeating expensive model forward passes, optionally save compressed per-example sufficient statistics rather than raw router logits.

Suggested arrays:

```text
prompt_hard_count        [N, L, E]
prompt_soft_mass         [N, L, E]
answer_hard_count        [N, L, E]
answer_hard_loss_sum     [N, L, E]
answer_soft_mass         [N, L, E]
answer_soft_loss_sum     [N, L, E]
answer_loss_sum          [N]
answer_token_count       [N]
```

Use compressed NPZ, Zarr, or another chunked format. Do not store full vocabulary logits.

## 22. Required Output Structure

```text
results/
├── manifests/
│   ├── run_config.yaml
│   ├── environment.json
│   └── sample_indices.json
├── reference/
│   ├── global_per_layer.csv
│   ├── global_per_expert.parquet
│   ├── length_matched_per_layer.csv
│   └── reference_metadata.json
├── gsm8k/
│   ├── seed_42/
│   │   ├── per_layer.csv
│   │   ├── per_expert.parquet
│   │   ├── per_example.parquet
│   │   └── summary.json
│   └── ...
├── medmcqa/
├── arc_challenge/
├── mmlu/
└── summary/
    ├── dataset_comparison.csv
    ├── seed_stability.csv
    ├── metric_correlations.csv
    ├── subgroup_comparison.csv
    └── figures/
```

## 23. Per-Layer Output Schema

Each row should correspond to one dataset, subset, seed, mask mode, reference mode, answer mode, and layer.

Required columns:

```text
run_id
model_name
model_revision
dataset
subset
seed
mask_mode
reference_mode
answer_mode
layer_index_zero_based
layer_index_one_based
num_examples
num_prompt_tokens
num_answer_tokens
num_truncated_examples
hard_entropy_target
hard_entropy_reference
hard_entropy_target_normalized
hard_entropy_reference_normalized
soft_entropy_target
soft_entropy_reference
effective_experts_hard
effective_experts_soft
red_hard_raw
red_hard_clipped
red_soft_raw
red_soft_clipped
ead_hard
ead_soft
rlc_hard_pearson
rlc_hard_spearman
rlc_hard_weighted_pearson
rlc_soft_pearson
num_valid_experts_hard
num_valid_experts_soft
max_load_hard
top_1_load_hard
top_5_load_hard
top_10_load_hard
load_cv_hard
load_gini_hard
mean_answer_nll
warnings
```

## 24. Per-Expert Output Schema

Each row should correspond to one layer/expert under one dataset/seed/mask configuration.

Required columns:

```text
run_id
dataset
subset
seed
layer
expert
prompt_hard_assignment_count
prompt_hard_load_fraction
prompt_soft_mass
prompt_soft_load_fraction
answer_hard_assignment_count
answer_hard_load_fraction
answer_hard_loss_sum
answer_hard_mean_loss
answer_soft_mass
answer_soft_loss_sum
answer_soft_mean_loss
eligible_for_hard_rlc
eligible_for_soft_rlc
```

## 25. Additional Simple Predictors

The following dataset-level features must be included in the summary table as alternative explanations of any observed ordering:

```text
mean_answer_nll
median_answer_nll
mean_prompt_length
mean_answer_length
truncation_rate
mean_normalized_entropy
max_expert_load
load_cv
effective_num_experts
```

Later predictive-validity experiments should compare EPMI against these simpler features. Phase 0 should already collect them.

## 26. Required Figures

Generate at least:

1. Layer-wise hard RED for all four datasets, with variation across seeds.
2. Layer-wise hard EAD for all four datasets.
3. Layer-wise RLC Pearson and Spearman curves.
4. Expert-load heatmap: layer × expert for each dataset.
5. Target-minus-reference expert-load difference heatmap.
6. Effective number of experts by layer.
7. Dataset-level metric comparison with confidence intervals.
8. MMLU per-subject metric distribution.
9. MedMCQA per-subject metric distribution.
10. Hard-versus-soft metric scatter plots.
11. Global-reference-versus-length-matched-reference scatter plots.
12. Metric correlation matrix including simple baselines.

Figures must label layers consistently as either zero-based or one-based. Prefer one-based labels in scientific plots and preserve zero-based indices in machine-readable output.

## 27. Suggested Code Organization

```text
src/
├── config.py
├── data/
│   ├── base.py
│   ├── gsm8k.py
│   ├── medmcqa.py
│   ├── arc.py
│   ├── mmlu.py
│   └── reference.py
├── prompting.py
├── tokenization.py
├── model_loader.py
├── routing.py
├── losses.py
├── metrics/
│   ├── distributions.py
│   ├── entropy.py
│   ├── red.py
│   ├── ead.py
│   ├── rlc.py
│   └── aggregation.py
├── collectors.py
├── schemas.py
├── io.py
└── plotting.py
scripts/
├── collect_reference.py
├── collect_dataset.py
├── aggregate_results.py
└── make_figures.py
tests/
├── test_dataset_adapters.py
├── test_masks.py
├── test_causal_alignment.py
├── test_routing_distributions.py
├── test_metrics.py
├── test_batch_invariance.py
└── test_output_schemas.py
configs/
└── phase0.yaml
```

Avoid putting all dataset loading, model inference, metrics, and output logic into one script.

## 28. Suggested CLI

```bash
python scripts/collect_reference.py \
  --config configs/phase0.yaml

python scripts/collect_dataset.py \
  --config configs/phase0.yaml \
  --dataset gsm8k \
  --seed 42

python scripts/collect_dataset.py \
  --config configs/phase0.yaml \
  --dataset medmcqa \
  --seed 42

python scripts/aggregate_results.py \
  --results-dir results

python scripts/make_figures.py \
  --results-dir results
```

The collector should support safe resumption and skip already completed outputs only after validating their run manifest and schema version.

## 29. Numerical and Memory Requirements

- Run model inference in bfloat16 when supported.
- Convert router logits to float32 before softmax.
- Compute entropy, JSD, correlations, and final accumulations in float64 when practical.
- Use online accumulators to avoid storing complete router tensors.
- Immediately move sufficient statistics to CPU if GPU memory pressure is high.
- Do not save vocabulary logits.
- Ensure padding tokens do not contribute to routing or loss statistics.
- Ensure truncated sequences with no remaining answer token are excluded and logged.
- Correlation functions must handle constant input vectors and return missing with a warning rather than NaN silently propagating.

## 30. Required Unit and Integration Tests

### 30.1 Dataset adapters

- GSM8K correctly parses text after `####`.
- MedMCQA maps 1/2/3/4 to A/B/C/D.
- MMLU maps 0/1/2/3 to A/B/C/D.
- ARC correctly maps arbitrary original labels by position.
- Every normalized MCQ answer matches exactly one canonical choice.

### 30.2 Mask tests

- Padding does not appear in any metric mask.
- Fixed template text can be excluded from `prompt_content_mask`.
- `answer_mask` starts exactly at the gold answer.
- Mask results are unchanged by batch padding length.
- Truncation flags are correct.

### 30.3 Causal alignment test

Construct a short synthetic sequence with a known answer position and verify that the answer token loss is paired with router position one step earlier.

### 30.4 Distribution tests

- Hard assignment counts sum to `num_valid_tokens * k` for every layer.
- Soft masses sum to `num_valid_tokens` within tolerance.
- Every hard and soft distribution sums to one.
- Uniform distribution has normalized entropy one.
- Point-mass distribution has entropy zero.
- Effective experts equals E for a uniform distribution and one for a point mass.

### 30.5 RED tests

- Identical target/reference entropy gives RED zero.
- Lower target entropy gives positive RED.
- Higher target entropy gives negative raw RED.
- Clipped RED stays in [0,1].

### 30.6 EAD tests

- Identical distributions give EAD zero.
- EAD is symmetric.
- Base-2 EAD remains in [0,1].
- Zero-probability entries do not produce NaN.

### 30.7 RLC tests

- Perfectly increasing load/loss vectors give Pearson and Spearman +1.
- Perfectly decreasing vectors give -1.
- Constant vectors return missing with an explicit warning.
- Experts below the assignment threshold are excluded.
- Layers with fewer than the minimum valid experts return missing.

### 30.8 Batch-size invariance

Run the same small fixed sample with batch sizes 1 and 4. All aggregated routing counts and metrics must agree within numerical tolerance.

### 30.9 Padding invariance

Run the same examples alone and in batches with longer padded examples. Their per-example sufficient statistics must agree.

### 30.10 Determinism

Repeated execution on the same hardware, checkpoint, sample IDs, and configuration should reproduce the same hard routing counts exactly and floating-point metrics within tolerance.

## 31. Execution Order

Implement and run in this order:

### Stage A: smoke test

- Load the model and assert architecture properties.
- Run 8 examples from one dataset.
- Inspect router tensor shapes, probability sums, masks, and causal alignment.
- Save one debug batch.

### Stage B: small end-to-end test

- Use 64 examples per dataset and 128 reference examples.
- Run all dataset adapters and metrics.
- Verify output schemas and figures.
- Confirm batch-size and padding invariance.

### Stage C: full reference collection

- Collect and freeze 1,024 reference examples.
- Save per-layer and per-expert reference distributions.

### Stage D: full target collection

- Run 512 examples × 5 seeds for each dataset.
- Run GSM8K short-answer and full-answer modes.
- Run subject-level aggregation for MMLU and MedMCQA.

### Stage E: aggregate analysis

- Produce stability tables.
- Compare hard and soft variants.
- Compare global and length-matched references.
- Produce figures and an observation report.

## 32. Phase-0 Acceptance Criteria

The implementation is complete only when:

1. All four datasets load and normalize deterministically.
2. Model architecture assertions pass.
3. Router outputs are collected for all 16 layers.
4. Hard top-k assignment invariants pass for 64 experts and top-8 routing.
5. RED, EAD, and RLC are available per layer, per seed, and per dataset.
6. Raw RED values are preserved, including negative values.
7. EAD uses base-2 JSD and is verified to lie in [0,1].
8. RLC uses causally aligned answer-token loss.
9. Pearson, Spearman, and weighted RLC variants are reported.
10. Invalid RLC layers are marked missing rather than zero-filled.
11. MMLU and MedMCQA include subgroup outputs.
12. Results are invariant to batch size and padding within tolerance.
13. The same fixed reference sample is used across all datasets.
14. Global and length-matched reference comparisons are produced.
15. Five target calibration draws are complete for every dataset.
16. All required machine-readable schemas validate.
17. All required figures are generated.
18. Run/environment/sample manifests make the experiment reproducible.

## 33. Interpretation Rules

The initial report should follow these rules:

- Do not assume MedMCQA must have the largest EPMI components.
- Do not interpret high EAD alone as evidence that the expert pool is inadequate; it may indicate healthy domain specialization.
- Do not interpret high RLC as causal evidence that overloaded experts produce the errors.
- Distinguish high task loss from routing misalignment.
- Compare every proposed metric with simple load and NLL baselines.
- Treat MMLU overall and MMLU subject-macro results as different quantities.
- Report sensitivity to answer format, hard versus soft routing, and reference choice.
- Avoid ranking datasets by a composite EPMI if the two exploratory composite definitions disagree.
- Do not select a decision threshold from Phase-0 data.

## 34. Expected Phase-0 Deliverable

The final observation report should contain:

1. Data and model configuration.
2. Sample and token counts.
3. Per-layer RED, EAD, and RLC curves.
4. Seed stability results.
5. Expert-load heatmaps.
6. MMLU and MedMCQA subgroup analysis.
7. Hard/soft routing sensitivity.
8. Global/length-matched reference sensitivity.
9. GSM8K short/full-answer RLC comparison.
10. Comparison against answer NLL and simple load metrics.
11. A list of measurement failures, unstable layers, and implementation warnings.
12. A recommendation on whether the metrics are sufficiently stable to proceed to expert-creation experiments.

The conclusion at this stage should be limited to whether the diagnostic measurements appear reliable and informative. Whether they predict the utility of expert creation must be tested in a later adaptation experiment.

## 35. Primary References

- OLMoE model: <https://huggingface.co/allenai/OLMoE-1B-7B-0924>
- OLMoE Transformers implementation: <https://huggingface.co/docs/transformers/model_doc/olmoe>
- OLMoE source repository and pretraining data instructions: <https://github.com/allenai/OLMoE>
- GSM8K: <https://huggingface.co/datasets/openai/gsm8k>
- MedMCQA: <https://huggingface.co/datasets/openlifescienceai/medmcqa>
- ARC: <https://huggingface.co/datasets/allenai/ai2_arc>
- MMLU: <https://huggingface.co/datasets/cais/mmlu>
