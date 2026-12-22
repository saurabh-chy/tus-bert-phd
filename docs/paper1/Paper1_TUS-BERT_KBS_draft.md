# Paper 1 – TUS-BERT (Knowledge-Based Systems draft)

Dec 12, 2026 · @Saurabh Choudhary

## Front matter

**Draft status.** This is a full first draft of Paper 1 from the publication plan (Study 1, hypotheses H1 to H3), aimed at *Knowledge-Based Systems* (Elsevier), with *Expert Systems with Applications* and *Neural Computing and Applications* as backups. No experiments have been run yet, so every number is a marked placeholder such as **\[R: …\]**. Replace them only with measured values. Text in *\[Note: …\]* is guidance to delete before submission.

**Title.** TUS-BERT: Self-supervised set-sequence representation learning for time-use diaries with concurrent activities

**Author.** Saurabh Choudhary, Department of Computer Science and Engineering, \[University\]. *\[Note: add supervisor(s) as co-authors per university practice; add ORCID and corresponding-author email.\]*

### Highlights

*\[Note: Elsevier asks for 3 to 5 bullets of at most 85 characters each, including spaces.\]*

- Time-use diaries are modelled as ordered sequences of unordered activity sets
- A set encoder per slot makes embeddings invariant to within-slot row order
- Whole-slot, span and single-activity masking are compared at equal budgets
- Perturbation tests show the embeddings track timing, not just durations
- Evaluated on India's national Time Use Survey 2019 with leakage-safe splits

### Abstract

Time-use diaries record what people do across a day, when each activity happens and which activities overlap. Duration summaries discard this order, and sequence models that flatten concurrent activities into a token list make the representation depend on the arbitrary order in which those activities are recorded. We propose TUS-BERT, a hierarchical self-supervised model that encodes the activities in each half-hour slot as an unordered set with a permutation-invariant encoder, then models the 48 slots of the day with a lightweight transformer. We compare three masking objectives, masking single activities, whole slots or contiguous spans, at matched masking budgets, and train the model with a multi-label reconstruction loss. Using **\[R: N\]** person-day diaries from India's Time Use Survey 2019, split by household to prevent leakage, we compare TUS-BERT with duration features, engineered temporal features, an LSTM encoder and a parameter-matched flattened transformer. TUS-BERT reaches a masked-slot macro-F1 of **\[R: x.xx\]** against **\[R: x.xx\]** for the flattened transformer. **\[R: best masking strategy\]** masking gives the best frozen-probe performance, **\[R: +x.x\]** macro-F1 over single-activity masking. Perturbation tests confirm that TUS-BERT embeddings do not change when rows within a slot are reordered but do change when activities move to other times of day, while the flattened model changes in both cases. *\[Note: rewrite the last three sentences around the actual findings, including null results; KBS limits the abstract to about 250 words.\]*

**Keywords:** time-use diaries; self-supervised learning; set encoders; transformers; masked modelling; concurrent activities; representation learning

## 1. Introduction

A time-use diary records what a person did over a 24-hour day: sleep, paid work, cooking, childcare, travel, study and leisure. These diaries are the main source for measuring unpaid domestic and care work, which labour force surveys miss (Gershuny, 2000; Hirway, 2010). They also feed transport planning, household energy-demand models and lifestyle-health research (Dube et al., 2025). India ran its first national Time Use Survey (TUS) in 2019 and a second round in 2024, each covering several lakh respondents (National Statistical Office \[NSO\], 2020, 2025).

For machine learning, a diary is an unusual structured object. Its 48 half-hour slots form an **ordered** sequence, but the activities recorded inside one slot form a small **unordered** set. In TUS, up to three activities of at least 10 minutes each can be recorded in a slot (NSO, 2025). Two people can spend identical total time on paid work and childcare yet arrange them very differently across the day, and one may do them at the same time while the other does them in turn. Duration summaries cannot tell these days apart.

Existing methods each capture part of this structure. Survey reports and regressions use aggregate durations (Deshpande & Kabeer, 2024; NSO, 2020, 2025). Classical sequence analysis with optimal matching keeps the order of the day, but it treats each slot as one state and needs a distance for every pair of diaries, which grows quadratically with sample size (Abbott, 1995; Gabadinho et al., 2011; Lesnard, 2010; Studer & Ritschard, 2016). Self-supervised transformers learn reusable representations without labels (Devlin et al., 2019; Vaswani et al., 2017) and have been applied to sensor-based activity data (Karpekov et al., 2025) and multivariate time series (Zerveas et al., 2021). Applied naively to diaries, though, they flatten a slot's activities into a list of tokens. The same slot can then produce different embeddings depending only on the order in which the survey file lists its rows. Set-based networks are built to ignore such reordering (Lee et al., 2019; Zaheer et al., 2017), but they have not been combined with sequence models for time-use data.

We address this gap with **TUS-BERT**, a two-level model. A permutation-invariant set encoder summarises the activities in each slot, and a lightweight transformer reads the 48 slot summaries in time order. Pooling the final slot states gives a day-level embedding. We pre-train it with masked reconstruction and ask three questions, each tied to a hypothesis:

1. Does encoding slots as sets reconstruct masked slots better than a flattened transformer of matched size and budget? (H1)
2. Which masking objective (single activity, whole slot or contiguous span) yields the most useful frozen day embeddings? (H2)
3. Do the embeddings stay fixed when rows within a slot are reordered, yet change when the same activities move to other times of day? (H3)

The paper makes four contributions:

- **A set-sequence architecture for diaries.** TUS-BERT is, to our knowledge, the first model that treats concurrent activities within a time slot as a set and the day as a sequence of such sets.
- **A controlled comparison of masking objectives** for diary pre-training, run at matched masking budgets with a shared multi-label reconstruction task.
- **A perturbation test suite** that separates sensitivity to timing from sensitivity to row order while holding total durations fixed, together with frozen probes checked against control tasks (Hewitt & Liang, 2019).
- **A leakage-safe benchmark** on India's TUS 2019, with household-level splits, matched baselines and clustered uncertainty estimates. Pre-processing code, configurations and aggregate results are released.

We use TUS 2019 only. The 2024 round is held back, untouched, for the cross-round transfer study that follows this paper, so that its sealed test set is never seen during model development. Section 2 reviews related work, Section 3 defines the problem, Section 4 presents TUS-BERT, Section 5 describes the experimental setup, Section 6 reports results, and Section 7 discusses implications and limitations.

## 2. Related work

No prior method combines all three properties TUS-BERT targets: the order of the day, concurrency treated as a set, and reusable learned embeddings. Table 1 places the closest studies against these properties.

### 2.1 Time-use analysis

National time-use reports present participation rates and average minutes by sex, sector and age (NSO, 2020, 2025). Hirway (2010) reviews how such surveys make women's unpaid work visible in developing countries. In India, Field et al. (2023) designed and validated a low-cost time-use module for rural households, and Deshpande and Kabeer (2024) show that labour surveys undercount women's economic work because it overlaps with domestic work. These studies rely on durations and regressions. None models when activities occur or how they overlap.

### 2.2 Sequence analysis of daily activity

Abbott (1995) brought sequence analysis into the social sciences, and Lesnard (2010) adapted optimal-matching costs to the timing of activities in diaries. TraMineR (Gabadinho et al., 2011) made these methods standard, Studer and Ritschard (2016) compared dissimilarity measures, and Cornwell (2015) gives a book-length treatment. Vagni and Cornwell (2018) used optimal matching on the Multinational Time Use Study to find eight recurring patterns of everyday activity. These methods need an all-pairs distance matrix and produce no reusable features. Most assign one state per slot, so concurrency is dropped or folded into combined states.

### 2.3 Neural models of activity sequences

LSTMs (Hochreiter & Schmidhuber, 1997) were the first widely used deep sequence models. Ali et al. (in press) compared recurrent networks with econometric choice models for daily time use and found no clear predictive gain from the neural models. Hierarchical semi-Markov models with duration-aware dynamics have been fitted to time-use activity sequences (Dube et al., 2025). DISCOVER (Karpekov et al., 2025) combines self-supervised transformer learning with pattern discovery on smart-home sensor streams and is the nearest methodological precedent. Survey diaries differ from sensor streams in their fixed recording window, coded activity categories and explicit concurrency rules.

### 2.4 Self-supervised pre-training

The transformer (Vaswani et al., 2017) replaced recurrence with self-attention, and BERT (Devlin et al., 2019) showed that masked-token pre-training learns general representations without labels. SpanBERT (Joshi et al., 2020) found that masking contiguous spans improves those representations. Zerveas et al. (2021) adapted transformer pre-training to multivariate time series, and Wen et al. (2023) survey transformers for time series. Contrastive learning (Chen et al., 2020) is an alternative objective. Hierarchical attention networks (Yang et al., 2016), which encode words into sentences and sentences into documents, motivate the two-level design used here.

### 2.5 Learning on sets

DeepSets (Zaheer et al., 2017) showed that sum or mean pooling of element embeddings yields functions that do not depend on element order. The Set Transformer (Lee et al., 2019) adds attention among elements while keeping that property. Predicting which activities fill a masked slot is a multi-label task, whose methods and metrics are reviewed by Zhang and Zhou (2014). These tools have not been applied to concurrent activities in time-use diaries.

### 2.6 Evaluating learned representations

Linear probes test what information a frozen representation holds (Alain & Bengio, 2017), and control tasks guard against reading too much into probe accuracy (Hewitt & Liang, 2019). Gradient-boosted trees such as XGBoost (Chen & Guestrin, 2016) remain strong baselines on tabular features (Grinsztajn et al., 2022). Kapoor and Narayanan (2023) show that data leakage undermines many machine-learning studies, which motivates the household-level splits used here.

**Table 1.** Positioning of TUS-BERT against the closest prior work.

| Study | Data | Order of day | Concurrency as a set | Learned embeddings |
| --- | --- | --- | --- | --- |
| NSO (2020, 2025) | TUS 2019, 2024 (India) | No | No | No |
| Deshpande and Kabeer (2024) | Primary survey, West Bengal | No | No | No |
| Lesnard (2010) | French time-use survey | Yes | No | No |
| Vagni and Cornwell (2018) | Multinational Time Use Study | Yes | No | No |
| Ali et al. (in press) | Time-use diaries | Partly | No | No |
| DISCOVER (Karpekov et al., 2025) | Smart-home sensors | Yes | No | Yes |
| Zerveas et al. (2021) | Benchmark time series | Yes | No | Yes |
| Set Transformer (Lee et al., 2019) | General set tasks | No | Yes | Yes |
| **TUS-BERT (this paper)** | **TUS 2019 (India)** | **Yes** | **Yes** | **Yes** |

## 3. Problem formulation

A diary is a sequence of 48 slots, and each slot holds a set of between zero and three activity records. The goal is an encoder that maps a diary to a fixed-length vector, is unchanged by reordering within a slot, and remains sensitive to which slot an activity occupies.

Let C be the number of activity categories. Diary d is written as:

```latex
d = (S_1, S_2, \dots, S_{48}), \qquad S_t = \{ a_{t,1}, \dots, a_{t,k_t} \}, \quad 0 \le k_t \le 3
```

Each record a is a tuple of an activity code c in {1, …, C} and its supported attributes: location, paid or unpaid status, enterprise type, major-activity flag and duration within the slot. A slot with k = 0 is missing or padding and carries its own marker, distinct from a masked slot.

We seek an encoder f that maps d to a vector z in R^h and satisfies two properties.

**Within-slot permutation invariance.** For any slot t and any permutation π of its records, reordering the records leaves the embedding unchanged:

```latex
f(S_1, \dots, \pi(S_t), \dots, S_{48}) = f(S_1, \dots, S_t, \dots, S_{48})
```

**Temporal sensitivity.** Moving a record from slot t to slot t′, with all total durations kept equal, should in general change f(d). This is the property duration vectors lack by construction.

The first property is guaranteed by the architecture (Section 4.1). The second is tested empirically (Section 5.6), because a model can satisfy invariance trivially by ignoring time altogether.

**Learning signal.** No labels are used in pre-training. A subset M of slots is masked and the model predicts, for each masked slot s and category c, whether c is present. The target y is the multi-hot vector of the slot's codes. This framing handles the variable number of activities per slot without imposing an order on them.

## 4. TUS-BERT

TUS-BERT encodes a diary in two stages: a set encoder turns each slot's records into one vector, and a transformer reads the 48 slot vectors in time order. Figure 1 shows the pipeline. The day embedding used in every experiment is the masked mean of the final slot states.

*Diagram: TUS-BERT pools each slot as a set, then reads the 48 slots in order (Figure 1 · TUS-BERT architecture)*

Three of the 48 half-hour slots in one diary shown; up to three records per slot\
Slot t−1 · Sleep\
Slot t · Cooking · Childcare · listed in any order\
Slot t+1 · Paid work · Travel\
…\
…\
Set encoder, applied to every slot · embed each record, then pool by mean or attention: the order of records cannot change the output\
Slot vectors s1 … s48, plus time-of-day embeddings P1 … P48\
Day-level transformer · self-attention across the 48 slots in time order\
Day embedding z · masked mean of observed slot states · used in probes and perturbation tests\
Multi-label head (pre-training) · predicts which activity categories · were hidden in masked slots

**Figure 1.** TUS-BERT architecture. A shared set encoder turns each slot's records into one vector regardless of their order; a transformer then reads the 48 slot vectors in time order. The day embedding feeds all evaluations, and the multi-label head is used only in pre-training.

### 4.1 Activity and slot encoding

Each record a is embedded as the sum of learned embeddings for its activity code and each supported attribute, followed by layer normalisation:

```latex
\mathbf{e}(a) = \mathrm{LN}\big( E_{\text{code}}[c] + E_{\text{loc}}[\ell] + E_{\text{paid}}[p] + E_{\text{ent}}[q] + E_{\text{maj}}[m] + W_{\text{dur}}\,\delta \big)
```

Here δ is the record's duration within the slot, scaled to \[0, 1\]. The slot vector is a permutation-invariant pooling of its record embeddings. We test two poolings. **Mean pooling** follows DeepSets (Zaheer et al., 2017):

```latex
\mathbf{s}_t = \rho\Big( \frac{1}{k_t} \sum_{j=1}^{k_t} \phi\big(\mathbf{e}(a_{t,j})\big) \Big) + \mathbf{o}_t
```

where φ and ρ are two-layer MLPs and o is a slot-level overlap feature vector (number of records, a simultaneity flag, and an ambiguous-overlap marker; Section 5.2). **Attention pooling** replaces the mean with a single pooling-by-multihead-attention block from the Set Transformer (Lee et al., 2019), with one learned seed vector. Both are invariant to the order of a\_{t,1} … a\_{t,k} by construction. Empty, missing and masked slots receive separate learned vectors.

### 4.2 Day-level transformer

The 48 slot vectors are added to learned time-of-day position embeddings P\_t, and to a day-type embedding (weekday or non-normal day, as recorded in the survey). A transformer encoder (Vaswani et al., 2017) with L layers, H heads and hidden size h processes them:

```latex
(\mathbf{h}_1, \dots, \mathbf{h}_{48}) = \mathrm{Transformer}\big( \mathbf{s}_1 + P_1, \dots, \mathbf{s}_{48} + P_{48} \big), \qquad \mathbf{z} = \frac{1}{|V|} \sum_{t \in V} \mathbf{h}_t
```

where V is the set of observed (non-padded, non-missing) slots. A learned \[CLS\] token and attention pooling are tested only as ablations. Planned sizes are L = **\[R: 4\]**, H = **\[R: 4\]** and h = **\[R: 256\]**, fixed after the feasibility pilot on a 6 GB GPU.

### 4.3 Masking strategies

We compare three strategies at a matched masking budget ρ, defined as the expected share of activity records hidden per diary (ρ = **\[R: 0.15\]**).

- **Activity masking** hides individual records chosen at random. The rest of the slot stays visible.
- **Slot masking** hides every record in randomly chosen slots and replaces the slot vector with the mask vector.
- **Span masking** hides runs of consecutive slots, with span lengths drawn from a geometric distribution as in SpanBERT (Joshi et al., 2020) (mean **\[R: 3\]** slots, i.e. 1.5 hours).

When a record is hidden, its code and every attribute that could reveal it are removed, including paid status and enterprise type. The slot's overlap features are recomputed from the visible records only, so the count of hidden records is not leaked. The number of selected slots is adjusted per strategy so that the expected number of hidden records equals ρ across strategies.

### 4.4 Pre-training objective

For every slot that contains at least one hidden record, an output head predicts which categories were hidden. The loss is binary cross-entropy summed over affected slots M and categories:

```latex
\mathcal{L} = -\sum_{s \in \mathcal{M}} \sum_{c=1}^{C} w_c \Big[ y_{s,c} \log \hat{p}_{s,c} + (1 - y_{s,c}) \log (1 - \hat{p}_{s,c}) \Big]
```

Here y is 1 when category c is among the hidden records of slot s, p̂ is the predicted probability, and w\_c is an optional positive-class weight for rare categories, chosen on development data. An auxiliary objective that predicts the number of hidden records is added only if pre-processing shows that counts are recorded consistently (Section 5.2).

### 4.5 Flattened baseline

The flattened transformer is the direct comparison. It lists every record as its own token, in file order, and gives all records in a slot the same time position. Record embeddings, transformer depth and training budget follow TUS-BERT, and the width is adjusted so that parameter counts match within **\[R: 5%\]**. Because its input is a list, its output may change when rows within a slot are reordered; H3 tests whether it does in practice.

### 4.6 Ablations

Three ablations isolate the design choices: **no concurrency** (only the major activity of each slot is kept), **no position** (time-of-day embeddings removed), and **code only** (all attributes except the activity code removed). Mean versus attention pooling and masked-mean versus \[CLS\] day pooling are reported as secondary ablations.

## 5. Experimental setup

All models are trained and scored on TUS 2019 diaries split by household before any fitting, and every comparison is paired on identical test diaries and identical hidden regions.

### 5.1 Data

TUS 2019 was conducted by India's National Statistical Office from January to December 2019 using a stratified two-stage design (NSO, 2020). It recorded one reference day, 4:00 AM to 4:00 AM, for every household member aged six and above, in 48 slots of 30 minutes. The unit-level data were obtained from the National Data Archive under its terms of use. After cleaning (Section 5.2), the modelling set contains **\[R: N\]** person-day diaries from **\[R: N\]** households, with **\[R: x.x\]%** of slots holding more than one activity. The data cover **\[R: C\]** three-digit activity codes, grouped into **\[R: C′\]** categories for the reconstruction target. *\[Note: check the 2019 sample figures against the NSO report before quoting them.\]*

### 5.2 Pre-processing

The pipeline has six steps, and no model is trained until step 3 passes.

1. Parse the fixed-width files with the official layout and join the respondent and activity levels.
2. Rebuild household and person identifiers from the sampling and serial-number fields, and check uniqueness, valid time bounds, duplicates and overnight intervals.
3. Reproduce selected weighted activity summaries from the published report (NSO, 2020) to confirm the parse.
4. Reconstruct the 48 slots from the recorded intervals, keeping each record's duration in the slot, major-activity flag and simultaneity flag.
5. Treat multiple records in one slot as possibly sequential: overlap is recorded as documented, and ambiguous overlap gets an explicit marker.
6. Mark missing observations, padding and masked inputs with separate tokens.

We found **\[R: describe\]** for the 2019 practice, reported by data users, of filling some fields only for the major activity in multi-activity slots. *\[Note: report how many records were affected and how they were handled.\]*

### 5.3 Splits

Whole households are assigned to one partition: **\[R: 70\]%** training, **\[R: 15\]%** development and **\[R: 15\]%** test. Where sample sizes allow, first-stage units are also kept apart. Pre-processing statistics, hyperparameters, probe settings and early stopping use the development set only. The test set, including its masked regions, is fixed with a recorded seed before any model is developed.

### 5.4 Baselines

**Table 2.** Baselines and what each one can represent.

| Baseline | Input | Order of day | Concurrency |
| --- | --- | --- | --- |
| Duration vector | Minutes per category | No | No |
| Time-of-day profile | Category presence in each of 8 three-hour blocks | Coarse | No |
| Transition counts | Counts of category-to-category transitions | Partly | No |
| XGBoost (Chen & Guestrin, 2016) | All engineered features above | As features | No |
| LSTM encoder (Hochreiter & Schmidhuber, 1997) | Major activity per slot | Yes | No |
| Flattened transformer | Every record as a token | Yes | As a list |
| **TUS-BERT** | Records pooled per slot | Yes | As a set |

The engineered baselines enter the probe experiments (H2) and the perturbation tests (H3). Only models that can reconstruct a slot enter H1: the LSTM, the flattened transformer and TUS-BERT. The LSTM and flattened transformer are pre-trained with the same masked objective as TUS-BERT.

### 5.5 Frozen-embedding probes

A logistic-regression probe is trained on frozen day embeddings to predict labels never used as model input (Alain & Bengio, 2017). Two labels are pre-registered after the pilot: **\[R: highest education level, adults aged 25 to 59\]** and **\[R: usual principal activity status\]**. Each label and every field derived from it is excluded from the model inputs, and for activity status we test whether the paid or unpaid attribute leaks the label. Each probe is paired with a control task in which labels are reassigned at random within strata of age and sex (Hewitt & Liang, 2019). We report selectivity, the probe score minus the control score.

### 5.6 Perturbation tests

Three perturbations are applied to **\[R: N\]** test diaries. Each keeps total time per category unchanged.

- **P1, row shuffle:** records within each multi-activity slot are randomly reordered. A set encoder should not move; this checks the invariance claim and measures how much the flattened baseline moves.
- **P2, time shift:** a contiguous block of **\[R: 2 to 4\]** slots is swapped with another block of equal length elsewhere in the day.
- **P3, overlap change:** two concurrent activities in one slot are separated into adjacent slots, with the displaced activity swapped into the neighbouring slot to keep totals fixed.

For each diary and model we record the cosine distance between the original and perturbed embeddings. Duration vectors give zero distance under all three by construction, which serves as a reference.

### 5.7 Metrics and statistical testing

**Table 3.** Primary metric and test for each hypothesis.

| Hypothesis | Primary metric | Comparison and test |
| --- | --- | --- |
| H1 | Macro-F1 over categories on identical masked test slots; separate scores for rare categories | TUS-BERT vs flattened transformer, matched size and budget; paired bootstrap clustered by household |
| H2 | Probe macro-F1, balanced accuracy and selectivity | Activity vs slot vs span masking, matched ρ; paired clustered bootstrap |
| H3 | Cosine distance under P1, P2 and P3 | TUS-BERT vs flattened transformer; Wilcoxon signed-rank tests |

The shared H1 task hides whole slots so that all models are scored on the same targets, whatever objective they were trained with. Each configuration is trained with **\[R: 5\]** seeds. Seed-to-seed variation and resampling uncertainty are reported separately, as means with 95% intervals.

### 5.8 Implementation

Models are written in PyTorch with automatic mixed precision and trained with AdamW, a learning rate of **\[R: 1e-4\]** with linear warm-up and cosine decay, and a batch size of **\[R: 256\]** set from pilot memory measurements. Training runs on a laptop GPU with 6 GB of memory; final multi-seed runs use free cloud GPUs. The pilot recorded a peak memory of **\[R: x.x\] GB** and **\[R: x\]** minutes per epoch. Code and configurations are available at **\[R: repository URL\]**.

## 6. Results

*\[Note: every value in this section is a placeholder. Write each subsection's first sentence around the actual finding, and report null or reversed results as plainly as positive ones.\]*

### 6.1 Masked-slot reconstruction (H1)

TUS-BERT **\[R: outperforms / matches / underperforms\]** the parameter-matched flattened transformer on whole-slot reconstruction, with a macro-F1 difference of **\[R: +x.xx\]** (95% CI **\[R: x.xx to x.xx\]**).

**Table 4.** Whole-slot reconstruction on the TUS 2019 test set (mean over seeds, 95% CI).

| Model | Parameters | Macro-F1 | Micro-F1 | Macro-F1, rare categories |
| --- | --- | --- | --- | --- |
| LSTM encoder | \[R\] | \[R\] | \[R\] | \[R\] |
| Flattened transformer | \[R\] | \[R\] | \[R\] | \[R\] |
| TUS-BERT, mean pooling | \[R\] | \[R\] | \[R\] | \[R\] |
| TUS-BERT, attention pooling | \[R\] | \[R\] | \[R\] | \[R\] |

The gain is concentrated in **\[R: slots with two or more activities / care and domestic categories\]**. *\[Note: add a breakdown by number of activities in the slot; the set encoder is expected to help most where multitasking is frequent.\]*

### 6.2 Masking strategies (H2)

**\[R: Slot / span / activity\]** masking gives the highest probe selectivity on both pre-registered labels.

**Table 5.** Frozen-probe results by pre-training objective, at ρ = \[R: 0.15\].

| Representation | Education: macro-F1 | Education: selectivity | Activity status: macro-F1 | Activity status: selectivity |
| --- | --- | --- | --- | --- |
| Duration vector | \[R\] | \[R\] | \[R\] | \[R\] |
| Engineered features + XGBoost | \[R\] | \[R\] | \[R\] | \[R\] |
| TUS-BERT, activity masking | \[R\] | \[R\] | \[R\] | \[R\] |
| TUS-BERT, slot masking | \[R\] | \[R\] | \[R\] | \[R\] |
| TUS-BERT, span masking | \[R\] | \[R\] | \[R\] | \[R\] |

### 6.3 Invariance and sensitivity to timing (H3)

Under row shuffling (P1), TUS-BERT embeddings change by **\[R: 0, up to floating-point error\]**, while the flattened transformer moves by a median cosine distance of **\[R: x.xxx\]**.

**Table 6.** Median cosine distance between original and perturbed embeddings (interquartile range).

| Model | P1 row shuffle | P2 time shift | P3 overlap change |
| --- | --- | --- | --- |
| Duration vector | 0 | 0 | 0 |
| Flattened transformer | \[R\] | \[R\] | \[R\] |
| TUS-BERT | \[R: ≈ 0\] | \[R\] | \[R\] |

**Figure 2 (to produce).** Distributions of cosine distance under P1, P2 and P3, one panel per perturbation, TUS-BERT and the flattened transformer side by side.

### 6.4 Ablations

Removing **\[R: concurrency / position / attributes\]** causes the largest drop, **\[R: x.xx\]** macro-F1.

**Table 7.** Ablations of TUS-BERT (best masking strategy), change against the full model.

| Variant | Reconstruction macro-F1 | Probe selectivity (education) |
| --- | --- | --- |
| Full model | \[R\] | \[R\] |
| No concurrency (major activity only) | \[R\] | \[R\] |
| No time-of-day position | \[R\] | \[R\] |
| Activity code only | \[R\] | \[R\] |
| \[CLS\] day pooling | \[R\] | \[R\] |

### 6.5 What the embeddings capture

**Figure 3 (to produce).** A UMAP projection (McInnes et al., 2018) of test-set day embeddings, coloured by sex, sector and day type, with time-of-day activity profiles for **\[R: 3 to 4\]** illustrative regions. *\[Note: keep this descriptive. Routine discovery and its stability are the subject of Paper 2.\]*

## 7. Discussion

*\[Note: write the opening sentence around the main finding once results are in. The paragraphs below cover the outcomes the paper must address either way.\]*

### 7.1 When the set structure matters

Set encoding should help most where multitasking is common, such as care work alongside cooking, and little where slots hold one activity. If the gains in Section 6.1 concentrate in multi-activity slots, the set structure is doing useful work. If the flattened model performs as well, the result is still informative: it would mean row-order effects are small enough in practice that a simpler model suffices for these diaries, and the main value of TUS-BERT is its guaranteed invariance.

### 7.2 Choosing a masking objective

Slot and span masking hide information that cannot be recovered from the rest of the same slot, so the model must use neighbouring slots and the wider day. We therefore expect them to give more useful day embeddings than activity masking, which can often be solved from the activity's own slot. Section 6.2 tests this. Whichever objective wins, the matched-budget design means the difference reflects the objective rather than the amount of hidden data.

### 7.3 Relevance to measuring unpaid work

Indian evidence suggests that women's economic work is undercounted because it overlaps with domestic work (Deshpande & Kabeer, 2024; Field et al., 2023). A representation that keeps overlapping activities, instead of reducing each slot to its major activity, preserves exactly this information. The no-concurrency ablation (Section 6.4) measures how much is lost when it is dropped.

### 7.4 Limitations

- **One day per person.** Each diary describes a single reference day, so the embeddings describe days, not individual habits, and support no causal claims.
- **Recording rules.** Recall error, the 10-minute threshold, the three-activity limit and ambiguous overlap all shape what the model can learn.
- **Single round.** This paper uses TUS 2019 only. Whether the representation transfers to TUS 2024, where multiple-activity records are far more common, is tested in a separate study.
- **Probe labels.** Probe results show what information the embeddings contain. They are not intended for predicting personal attributes in deployment.
- **Survey weights.** Model metrics are unweighted. Weighted summaries are reported where results are meant to describe the population.

### 7.5 Ethics and data governance

The study uses anonymised secondary data released by the National Statistical Office for research. Its terms of use were followed, unit-level data are not redistributed, and no attempt was made to re-identify any household or person. Aggregate outputs were checked for disclosure risk in small groups. **\[R: Institutional Ethics Committee reference or exemption\]**.

## 8. Conclusion

TUS-BERT treats the activities in each half-hour slot as a set and the slots of the day as a sequence, giving day embeddings that are invariant to how a slot's records are listed. On India's Time Use Survey 2019 it **\[R: improves / matches\]** masked-slot reconstruction against a parameter-matched flattened transformer, **\[R: best strategy\]** masking gives the most informative frozen embeddings, and perturbation tests confirm that the embeddings respond to timing while ignoring within-slot row order. Household-level splits, matched baselines and clustered uncertainty make these comparisons robust to leakage and seed variation. The trained encoder is the basis for two follow-up studies: routine discovery from the embeddings, and transfer from the 2019 to the 2024 survey round.

## Declarations

**CRediT authorship contribution statement.** Saurabh Choudhary: Conceptualization, Methodology, Software, Formal analysis, Data curation, Writing – original draft, Visualization. **\[R: Supervisor\]**: Supervision, Writing – review and editing.

**Declaration of competing interest.** The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

**Data availability.** The Time Use Survey 2019 unit-level data are available from the National Data Archive of the Ministry of Statistics and Programme Implementation (microdata.gov.in) after registration. The authors are not permitted to redistribute them. Pre-processing code, model code, configurations and aggregate results are available at **\[R: repository URL\]**.

**Declaration of generative AI use.** *\[Note: Elsevier requires a statement if AI tools were used in writing. Describe how they were used and confirm that the authors reviewed and take responsibility for the content.\]*

**Funding.** **\[R: funding source, or "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."\]**

**Acknowledgements.** **\[R: optional\]**

## References

*\[Note: APA 7th edition. In Word, give the list a 0.5-inch hanging indent and double spacing. DOIs are shown where already verified; look up the rest in Crossref or Zotero before submission, and add any 2025–2026 work on transformers for activity or diary data that a fresh search finds.\]*

Abbott, A. (1995). Sequence analysis: New methods for old ideas. *Annual Review of Sociology*, *21*, 93–113.

Alain, G., & Bengio, Y. (2017). *Understanding intermediate layers using linear classifier probes* \[Workshop paper\]. International Conference on Learning Representations, Toulon, France.

Ali, A., Bhaduri, E., & Choudhury, C. F. (in press). Comparing econometric and machine learning algorithms for modelling daily time-use patterns. *Transportmetrica A: Transport Science*.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). Association for Computing Machinery. https://doi.org/10.1145/2939672.2939785

Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. In *Proceedings of the 37th International Conference on Machine Learning* (pp. 1597–1607). PMLR.

Cornwell, B. (2015). *Social sequence analysis: Methods and applications*. Cambridge University Press.

Deshpande, A., & Kabeer, N. (2024). Norms that matter: Exploring the distribution of women's work between income generation, expenditure-saving and unpaid domestic responsibilities in India. *World Development*, *174*, Article 106435. https://doi.org/10.1016/j.worlddev.2023.106435

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies* (Vol. 1, pp. 4171–4186). Association for Computational Linguistics. https://doi.org/10.18653/v1/N19-1423

Dube, R., Gautam, N., Banerjee, A., & Nagarajan, H. (2025). *Hierarchical semi-Markov models with duration-aware dynamics for activity sequences* (arXiv:2509.18414). arXiv. https://arxiv.org/abs/2509.18414

Field, E., Pande, R., Rigol, N., Schaner, S., Stacy, E., & Troyer Moore, C. (2023). Measuring time use in rural India: Design and validation of a low-cost survey module. *Journal of Development Economics*, *164*, Article 103105. https://doi.org/10.1016/j.jdeveco.2023.103105

Gabadinho, A., Ritschard, G., Müller, N. S., & Studer, M. (2011). Analyzing and visualizing state sequences in R with TraMineR. *Journal of Statistical Software*, *40*(4), 1–37. https://doi.org/10.18637/jss.v040.i04

Gershuny, J. (2000). *Changing times: Work and leisure in postindustrial society*. Oxford University Press.

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? In *Advances in Neural Information Processing Systems 35: Datasets and Benchmarks Track*.

Hewitt, J., & Liang, P. (2019). Designing and interpreting probes with control tasks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing* (pp. 2733–2743). Association for Computational Linguistics.

Hirway, I. (2010). Time-use surveys in developing countries: An assessment. In R. Antonopoulos & I. Hirway (Eds.), *Unpaid work and the economy* (pp. **\[R: pages\]**). Palgrave Macmillan.

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, *9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Joshi, M., Chen, D., Liu, Y., Weld, D. S., Zettlemoyer, L., & Levy, O. (2020). SpanBERT: Improving pre-training by representing and predicting spans. *Transactions of the Association for Computational Linguistics*, *8*, 64–77. https://doi.org/10.1162/tacl_a_00300

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, *4*(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804

Karpekov, A., Iyer, A., Dhekane, S. G., Chernova, S., & Plötz, T. (2025). *DISCOVER: Identifying patterns of daily living in human activities from smart home data* (arXiv:2503.01733). arXiv. https://arxiv.org/abs/2503.01733

Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019). Set Transformer: A framework for attention-based permutation-invariant neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (pp. 3744–3753). PMLR.

Lesnard, L. (2010). Setting cost in optimal matching to uncover contemporaneous socio-temporal patterns. *Sociological Methods & Research*, *38*(3), 389–419.

McInnes, L., Healy, J., & Melville, J. (2018). *UMAP: Uniform manifold approximation and projection for dimension reduction* (arXiv:1802.03426). arXiv. https://arxiv.org/abs/1802.03426

National Statistical Office. (2020). *Time use in India-2019*. Ministry of Statistics and Programme Implementation, Government of India.

National Statistical Office. (2025). *Time use in India, 2024*. Ministry of Statistics and Programme Implementation, Government of India. https://mospi.gov.in/sites/default/files/publication_reports/TUS_Report_2024_28.03.2025F.pdf

Studer, M., & Ritschard, G. (2016). What matters in differences between life trajectories: A comparative review of sequence dissimilarity measures. *Journal of the Royal Statistical Society: Series A (Statistics in Society)*, *179*(2), 481–511.

Vagni, G., & Cornwell, B. (2018). Patterns of everyday activities across social contexts. *Proceedings of the National Academy of Sciences*, *115*(24), 6183–6188. https://doi.org/10.1073/pnas.1718020115

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems 30* (pp. 5998–6008). Curran Associates.

Wen, Q., Zhou, T., Zhang, C., Chen, W., Ma, Z., Yan, J., & Sun, L. (2023). Transformers in time series: A survey. In *Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence* (pp. 6778–6786). https://doi.org/10.24963/ijcai.2023/759

Yang, Z., Yang, D., Dyer, C., He, X., Smola, A., & Hovy, E. (2016). Hierarchical attention networks for document classification. In *Proceedings of the 2016 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies* (pp. 1480–1489). Association for Computational Linguistics.

Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R., & Smola, A. (2017). Deep sets. In *Advances in Neural Information Processing Systems 30*. Curran Associates.

Zerveas, G., Jayaraman, S., Patel, D., Bhamidipaty, A., & Eickhoff, C. (2021). A transformer-based framework for multivariate time series representation learning. In *Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining* (pp. 2114–2124). Association for Computing Machinery.

Zhang, M.-L., & Zhou, Z.-H. (2014). A review on multi-label learning algorithms. *IEEE Transactions on Knowledge and Data Engineering*, *26*(8), 1819–1837. https://doi.org/10.1109/TKDE.2013.39
