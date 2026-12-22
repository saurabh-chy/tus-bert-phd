# PhD Research Proposal: Set-Sequence Representation Learning for Time-Use Diaries

Dec 11, 2026 · @Saurabh Choudhary

## Proposed title and abstract

**Proposed title:** Hierarchical Set-Sequence Transformers for Self-Supervised Learning of Concurrent Daily Activity Patterns in India

**Candidate:** Saurabh Choudhary

**Department:** Computer Science and Engineering

**Data source:** Time Use Survey (TUS) 2019 and 2024, National Statistical Office (NSO), Ministry of Statistics and Programme Implementation (MoSPI), Government of India. Secondary, anonymised unit-level data.

**Keywords:** time-use diaries, self-supervised learning, set encoders, transformers, masked modelling, concurrent activities, routine discovery, cross-round transfer

### Abstract

Time-use diaries record what people do over a day, when each activity happens and, where the survey captures it, which activities overlap. Two people can spend the same total time on paid work and childcare while arranging those activities very differently. Duration summaries hide this difference. A sequence model can keep the timing, but flattening concurrent activities into an ordinary token sequence makes the representation depend on the arbitrary order in which those activities are listed.

This research proposes **TUS-BERT**, a self-supervised model that encodes the activities recorded within each time slot as an unordered set and then models the ordered sequence of slots across the day. It compares individual-activity, whole-slot and contiguous-span masking to find which objectives produce useful day-level representations. India's Time Use Surveys of 2019 and 2024 provide the empirical setting \[1–3\].

The thesis has three studies. Study 1 tests the proposed representation against duration features, engineered temporal features and sequence models. Study 2 examines whether the embeddings recover stable and interpretable routines. Study 3 evaluates whether a representation trained on 2019 generalises to a held-out 2024 sample, and whether a separate pool of unlabelled 2024 diaries improves the transfer. The outputs are a reproducible model, an evaluation protocol, and evidence on where modelling timing and concurrency improves performance.

### Plain-language summary

India's Time Use Survey asks lakhs of people what they did, half-hour by half-hour, over one full day. People often do two or three things at once, such as cooking while minding a child. This research builds an AI model that learns a compact summary of each person's day while respecting both the timing of activities and the fact that some happen together. It then checks whether these summaries reveal common types of daily routine in India, and whether a model built on 2019 data still works on 2024 data. The model runs on an ordinary laptop with a 6 GB graphics card.

## 1. Introduction

### 1.1 Background

A time-use survey asks people to record what they did over a 24-hour day: sleep, paid work, cooking, childcare, travel, study and leisure. Such diaries are the main source for measuring unpaid domestic and care work, which labour force surveys miss \[4, 5\]. They also inform transport planning, household energy-demand modelling and lifestyle-health research \[17\].

India ran a pilot time-use survey in six states in 1998–99 and its first national survey in 2019 \[1\]. The second national round, TUS 2024, was carried out from January to December 2024 \[2, 3\]. Its reference day ran from 4:00 AM on the day before the interview to 4:00 AM on the interview day, divided into 48 slots of 30 minutes. Where several activities took place in one slot, up to three activities lasting at least 10 minutes each were recorded \[2\].

### 1.2 Motivation

For computer science, these diaries pose a structured learning problem. Each day is an **ordered** sequence of slots, while the activities inside one slot form a small **unordered** group that may be simultaneous or may follow one another within the half hour. Duration summaries lose the order of the day. Classical sequence analysis keeps the order but becomes expensive at national scale, because it compares every pair of diaries \[9–12\].

Self-supervised transformers learn reusable representations without manual labels \[20, 21\] and have been applied to sensor-based activity data \[18\]. Applied naively to diaries, however, they flatten a slot's activities into a list, so the representation can change when the same activities are simply listed in a different order. Set-based neural networks are designed to be insensitive to such reordering \[28, 29\], but they have not been combined with sequence models for time-use diaries.

### 1.3 Problem statement

There is no tested method that learns day-level representations from national time-use diaries while (a) respecting the order of slots across the day, (b) treating concurrent activities within a slot as a set, and (c) being evaluated rigorously for routine discovery and for transfer between survey rounds. This research develops and tests such a method on India's TUS 2019 and 2024.

## 2. Literature survey

The literature falls into six streams. Each is strong on its own, but none combines set-aware encoding of concurrent activities, self-supervised sequence learning and rigorous cross-round evaluation on national time-use diaries.

### 2.1 Time-use research in India

India's national reports present participation rates and average minutes by sex, sector and age \[1, 2\]. Hirway \[4\] reviews how time-use surveys in developing countries make women's unpaid work visible. Field et al. \[7\] designed and validated a low-cost time-use module for rural India and note that no large-scale Indian time-use data existed between 1998 and 2019. Deshpande and Kabeer \[8\] show that standard labour surveys undercount women's economic work in India because it overlaps with domestic work. These studies, including the first machine-learning applications such as random forests predicting unpaid care time from TUS 2019 \[49\], use aggregate durations or regressions. None models the order of the day or the overlap of activities.

### 2.2 Classical sequence analysis

Abbott \[9\] introduced sequence analysis to the social sciences. Optimal matching (OM) measures how many edits turn one sequence into another, and Lesnard \[10\] adapted its costs to the timing of activities in time-use diaries. TraMineR \[11\] made these methods standard in R, Studer and Ritschard \[12\] compared dissimilarity measures, and Cornwell \[13\] gives a book-length treatment. Using the Multinational Time Use Study, Vagni and Cornwell \[14\] found eight recurring patterns of everyday activity across countries and decades, and Vagni \[15\] linked such patterns to social class. These methods are credible baselines for routine discovery, but they need an all-pairs distance matrix and produce no reusable features. Most treat each slot as a single state, so concurrency is either dropped or turned into combined states.

### 2.3 Machine learning on activity sequences

Recurrent networks, especially LSTMs \[19\], were the first deep models for sequences. Ali et al. \[16\] compared recurrent networks with econometric choice models for daily time use and found no evidence that the data-driven models predicted time use better. Ismail Fawaz et al. \[23\] reviewed deep learning for time-series classification. Hierarchical semi-Markov models have been used for time-use activity sequences in energy applications \[17\]. DISCOVER \[18\] combines self-supervised transformer learning with pattern discovery from smart-home sensor streams and is the closest methodological precedent. A self-supervised activity-chain encoder has also been applied to mobile-phone location data to find daily activity patterns \[51\]. Concurrent and interleaved activities have been recognised from sensor streams with recurrent and attention models \[50\], but as supervised recognition on sensor data, not as representations of coded diaries. Survey diaries differ: the recording window, activity codes, concurrency rules and survey design constrain what can be learned and how it should be evaluated.

### 2.4 Transformers and self-supervised pre-training

The transformer \[20\] replaced recurrence with self-attention. BERT \[21\] showed that masked-token pre-training learns general representations without labels, and SpanBERT \[22\] showed that masking contiguous spans can improve them. Zerveas et al. \[24\] adapted transformer pre-training to multivariate time series, and Wen et al. \[25\] surveyed transformers for time series. Contrastive learning \[26\] is an alternative self-supervised approach. Hierarchical models that encode small units first and then the sequence of units, such as hierarchical attention networks \[27\], motivate the two-level design proposed here.

### 2.5 Set-based and multi-label learning

DeepSets \[28\] proved that sum- or mean-pooling of element embeddings gives functions that do not depend on element order, and the Set Transformer \[29\] uses attention to model interactions inside a set while keeping that property. Predicting which activities are present in a masked slot is a multi-label problem, for which Zhang and Zhou \[30\] review methods and metrics. These tools have not been applied to concurrent activities in time-use diaries.

### 2.6 Clustering, probing, transfer and evaluation

UMAP \[31\] and HDBSCAN \[32\] are widely used to visualise and cluster learned embeddings. Silhouette \[33\] and Davies–Bouldin \[34\] scores measure separation, while Hennig \[35\] assesses whether clusters are stable under resampling. Gradient-boosted trees such as XGBoost \[36\] remain strong on tabular data \[37\]. Linear probes test what a frozen representation contains \[38\], but control tasks are needed to avoid over-reading probe results \[39\]. Domain-adaptation theory \[40\], adversarial adaptation \[41\] and continued pre-training on unlabelled target-domain data \[42\] address shifts between datasets, and kernel two-sample tests measure such shifts \[43\]. Kapoor and Narayanan \[44\] show that data leakage undermines many ML-based studies. Clustered resampling \[45\] and design-based survey estimation \[46\] give valid uncertainty for clustered survey samples. Deep learning on Indian survey data so far focuses on predicting poverty and health from satellite imagery \[47, 48\], not on time use.

### 2.7 Summary of key studies

**Table 1.** Comparison of key studies with this proposal

| Study | Data | Method | Order of day | Concurrency as a set | Learned embeddings | Limitation for this research |
| --- | --- | --- | --- | --- | --- | --- |
| MoSPI reports \[1, 2\] | TUS 2019, 2024 (India) | Descriptive statistics | No | No | No | Averages only |
| Field et al. 2023 \[7\] | Primary survey, rural India | Survey design and validation | No | No | No | Not a national sample |
| Deshpande and Kabeer 2024 \[8\] | Primary survey, West Bengal | Regression | No | No | No | One state; durations only |
| Lesnard 2010 \[10\] | French time-use survey | Optimal matching | Yes | No | No | Quadratic cost; no features |
| Vagni and Cornwell 2018 \[14\] | Multinational Time Use Study | OM and clustering | Yes | No | No | No India data; one state per slot |
| Ali et al. 2026 \[16\] | Time-use diary data | RNN versus choice model | Partly | No | No | Predicts time allocation, not representations |
| DISCOVER 2025 \[18\] | Smart-home sensors | Transformer and clustering | Yes | No | Yes | Sensor events, not survey diaries |
| Zerveas et al. 2021 \[24\] | Benchmark time series | Transformer pre-training | Yes | No | Yes | Numeric signals, not activity codes |
| Set Transformer 2019 \[29\] | General set tasks | Attention over sets | No | Yes | Yes | No sequence of sets |
| Daoud et al. 2023 \[48\] | Satellite images and NFHS, India | CNN transfer learning | No | No | Yes | Images, not time use |
| **This proposal** | **TUS 2019 and 2024, all-India** | **Set encoder within slot, transformer across slots** | **Yes** | **Yes** | **Yes** | — |

## 3. Research gaps

Five gaps follow from the survey. Novelty rests on the representation, the masking strategy and evidence from controlled tests, not on simply applying deep learning to a new dataset.

**Table 2.** Research gaps and the objectives that address them

| # | Gap | Evidence | Addressed by |
| --- | --- | --- | --- |
| G1 | Indian time-use data is analysed through average durations and regressions; the order of activities across the day is not modelled. | \[1, 2, 7, 8\] | O2 |
| G2 | Sequence models flatten concurrent activities into a list, so the representation can depend on arbitrary row order. No study compares flattened encodings with a slot-as-set design on survey diaries. | \[18, 24, 28, 29\] | O2 |
| G3 | It is not known which masking objective (single activity, whole slot or contiguous span) gives the most useful day-level representations for diaries. | \[21, 22\] | O2 |
| G4 | Routine discovery relies on optimal matching, which is costly at national scale; routines from learned embeddings have not been tested for stability and interpretability against it. | \[10, 14, 35\] | O3 |
| G5 | Transfer of diary representations between survey rounds, and the value of unlabelled data from the newer round, has not been evaluated with leakage-safe, sealed test sets. | \[40–44\] | O4 |

### 3.1 Novelty of this research

The novelty lies in five contributions. Each is checked against the closest prior work, and none depends only on applying deep learning to a new dataset.

1. **A set-sequence representation of diaries.** The first self-supervised model that treats the activities within a half-hour slot as an unordered set and the slots of the day as an ordered sequence. Closest prior work encodes sensor events or mobility chains as flat sequences \[18, 51\], or recognises concurrent activities from sensor streams with supervised models \[50\]; none models coded time-use diaries this way.
2. **Diary-specific masking evidence.** The first controlled comparison of activity, whole-slot and span masking for time-use diaries, at matched budgets.
3. **Invariance and timing tests as an evaluation standard.** Perturbation tests that prove a diary model ignores arbitrary listing order but responds to real changes in timing, proposed as a reusable check for any diary model.
4. **Harmonised concurrency across India’s two survey rounds.** Profiling shows that the two rounds record multitasking differently (Section 5.3). This research documents the difference and builds a slot-level harmonisation, so that concurrency can be compared between 2019 and 2024 for the first time without a spurious jump.
5. **Leakage-safe, design-aware evaluation on national survey data.** Household-level splits, a sealed 2024 test set, survey weights and a consistency check against official statistics (Section 6.3). Machine learning on Indian time-use data has so far used tabular models on aggregate durations \[49\]; this research supplies the first sequence-level benchmark protocol for these surveys.

## 4. Research questions, objectives and hypotheses

### 4.1 Aim

To develop and rigorously evaluate a self-supervised set-sequence model that learns day-level representations from time-use diaries, respecting both the order of the day and concurrent activities, and to test its value for routine discovery and transfer between survey rounds.

### 4.2 Research questions

- **RQ1.** Does explicitly modelling timing and within-slot concurrency improve diary representations compared with duration features, engineered temporal features and flattened sequence models? Which masking objective works best?
- **RQ2.** Are routines derived from the embeddings stable and interpretable, compared with routines from duration-based clustering and optimal matching?
- **RQ3.** How well do representations learned from 2019 transfer to 2024, and does continued pre-training on unlabelled 2024 diaries improve the transfer?

### 4.3 Objectives

1. **O1.** Build a verified, harmonised diary dataset from TUS 2019 and 2024 and run a feasibility pilot on a 6 GB GPU.
2. **O2 (Study 1).** Develop the set-sequence encoder (TUS-BERT), compare masking objectives, and test it against matched baselines with reconstruction, frozen-probe and perturbation tests.
3. **O3 (Study 2).** Discover routines from the embeddings and evaluate their stability, coverage and interpretability against classical methods; estimate their weighted prevalence.
4. **O4 (Study 3).** Evaluate transfer from 2019 to a sealed 2024 test set, with and without continued pre-training on a separate unlabelled 2024 pool, and estimate changes in routine prevalence between rounds.

### 4.4 Hypotheses

- **H1 (RQ1).** With parameter counts and training budgets matched, the set-sequence encoder reconstructs masked slots at least as well as the flattened transformer overall, and better (higher macro-averaged multi-label F1) on slots that contain concurrent activities.
- **H2 (RQ1).** Whole-slot or contiguous-span masking gives higher frozen-probe performance than individual-activity masking at the same masking budget.
- **H3 (RQ1).** The set-sequence embeddings respond to timing perturbations (the same activities moved to other slots, total durations unchanged) at least as strongly as the flattened model’s embeddings. The flattened model’s sensitivity to mere within-slot reordering, to which the set encoder is immune by design, is non-zero and its size is measured.
- **H4 (RQ2).** Routines from set-sequence embeddings are at least as stable across resamples as routines from optimal matching on the same subset, within a non-inferiority margin fixed before analysis, while needing far less computation; they are more stable than routines from duration-based clustering.
- **H5 (RQ3).** The performance gap between held-out 2019 data and the sealed 2024 test set is estimated with confidence intervals, with no direction assumed. Where the gap is significant, continued self-supervised pre-training on the unlabelled 2024 pool reduces it compared with the source-only model; where it is not, the result is reported as evidence that the representation transfers across rounds.

### 4.5 Mapping

**Table 3.** Mapping of gaps, research questions, objectives, hypotheses and studies

| Gap | Research question | Objective | Hypotheses | Study |
| --- | --- | --- | --- | --- |
| All | — | O1 | — | Data and pilot |
| G1, G2, G3 | RQ1 | O2 | H1, H2, H3 | Study 1 |
| G4 | RQ2 | O3 | H4 | Study 2 |
| G5 | RQ3 | O4 | H5 | Study 3 |

## 5. Data and diary construction

The study uses the National Statistical Office's Time Use Surveys of 2019 and 2024, downloaded free after registration from MoSPI's microdata portal \[1–3\]. Both are repeated cross-sections: each diary describes one reference day of one person, so comparisons between rounds concern groups and distributions, not individuals. The counts below come from profiling the unit-level files and match the portal's data dictionaries.

### 5.1 Survey profile

**Table 4.** The two survey rounds at a glance

| Item | TUS 2019 | TUS 2024 |
| --- | --- | --- |
| Fieldwork | January–December 2019 | January–December 2024 |
| Reference day | 4:00 AM to 4:00 AM, 48 slots of 30 minutes | 4:00 AM to 4:00 AM, 48 slots of 30 minutes |
| Release format | Five level files (household, person and activity blocks) | One person-activity file, 41 variables |
| Persons | 447,250 in the person block; 445,299 with activity records | 4,54,192 enumerated, aged 6 and above |
| Activity records | 9,436,777 | 10,128,216 (plus 83,262 blank rows for persons without a diary) |
| Records per person, median / maximum | 20 / 70 | 21 / 69 |
| Distinct 3-digit activity codes (ICATUS 2016) | 165 | 166 |
| Weights | NSC, MULT | NSC, MULT |

Each activity record is a time interval in 30-minute steps that can span several slots (for example 08:30–13:00), so records must be expanded into slots before modelling.

### 5.2 Variables used

**Table 5.** Variables used, with their 2019 equivalents

| Group | TUS 2024 variable | TUS 2019 equivalent | Role |
| --- | --- | --- | --- |
| Household and person keys | FSU\_Serial\_No, Sample\_HH\_No, Activity\_Member\_Serial\_No | fsu, b1q4, b6q1 | Record linkage and household-level splits |
| Design | Sector, NSS\_Region, Stratum, Sub\_Stratum, Sub\_Round | sector, nss\_region, stratum, sub\_stratum, subround | Design-based estimates; season |
| Time interval | Time\_From, Time\_To, Activity\_Serial\_No | b6q4, b6q5, b6q3 | Slot construction |
| Concurrency | Multiple\_Activity\_Flag, Simultaneous\_Activity\_Flag, Major\_Activity\_Flag | b6q6, b6q7, b6q9 | Within-slot overlap (see Section 5.3) |
| Activity attributes | Activity\_Code\_3Digit, Activity\_Location, Unpaid\_Paid\_Status, Enterprise\_Type | b6q10, b6q11, b6q12, b6q13 | Activity embedding |
| Respondent profile | Gender, Age, Highest\_Education, Principal\_Activity\_Status | Person-block fields (Levels 02 and 04) | Probe labels and subgroup summaries; never inputs when used as a label |
| Diary context | Day\_of\_Week, Type\_of\_Day, Response\_Code | Equivalent fields in the person block | Filtering and conditioning |
| Weights | NSC, MULT | nsc, mult | Population estimates |

### 5.3 Recording of concurrent activities

The two rounds record concurrency differently, and a naive comparison would invent a change that did not happen. In 2019 the multiple- and simultaneous-activity flags are filled only on the major-activity row of a slot: the 1,735,661 blank multiple-activity values match exactly the 1,735,661 non-major rows. In 2024 the flags are filled on every row of a multi-activity slot.

**Table 6.** Share of activity records involving concurrent activities

| Measure | TUS 2019 | TUS 2024 |
| --- | --- | --- |
| Records flagged as multiple activity, as released | 20.1% (major rows only) | 33.4% |
| Records lying in a multi-activity slot (comparable measure) | 34.8% | 33.4% |
| Multi-activity slot-intervals per diary | About 3.5 | About 3.5 |

Measured comparably, concurrency is almost unchanged between rounds; the apparent rise from 20.1% to 33.4% is a recording-format artefact. Concurrency is therefore harmonised at slot level, using the major row's simultaneity flag for the whole slot in both rounds.

### 5.4 Data preparation

1. Read the files with each round's official layout and convert them to Parquet, keeping all columns as text until types are checked.
2. Join the 2019 level files on household and person keys; drop the 83,262 blank 2024 rows and confirm that the remaining person-activity keys are unique.
3. Expand each record's interval into the 48 slots (slot 0 = 04:00–04:30) and keep start and end times, durations and major-activity status.
4. Apply the official all-activities rule, which splits a slot's 30 minutes equally among its k activities (30/k minutes each), and reproduce published 2019 figures with weights MULT and MULT/NSC. The validation target is the 2019 release: participation in unpaid domestic services of 26.1% for men and 81.2% for women, at 97 and 299 minutes per participant.
5. Mark ambiguous overlap explicitly, and distinguish missing observations, padding and masked inputs with separate markers.

### 5.5 Cross-round harmonisation

Build a versioned mapping for activity codes, timing, location, paid/unpaid status, concurrency and probe labels. Run the main transfer study only on fields present in both rounds, record what each mapping loses, and compare broad and fine activity groupings where possible. Document differences in instruments, coding and sample composition, such as the concurrency recording in Section 5.3, before interpreting any change in routine prevalence.

### 5.6 Splits and survey weights

Assign whole households to a single partition before any model fitting; where sample sizes allow, keep first-stage units apart for the primary within-round evaluation. Fit pre-processing, tune models and choose clustering settings on development data only. Use survey weights and design variables for population prevalence and weighted predictive summaries \[46\], and report unweighted model metrics alongside. Document the treatment of incomplete and unusual-day diaries.

## 6. Proposed model: TUS-BERT

TUS-BERT represents a diary at two levels: an order-invariant encoder summarises the activities inside each slot, and a lightweight transformer reads the 48 slot summaries in time order. A pooled day vector is the diary embedding used in all three studies.

*Diagram: Activities in a slot are pooled as a set, then the 48 slots are read in order (Figure 1. Proposed TUS-BERT architecture · set encoder within slots, transformer across slots)*

Diary of one person-day (TUS record) · 48 half-hour slots, 4 AM to 4 AM; up to three activities per slot\
Activity embedding (one per recorded activity) · Activity code + location + paid/unpaid + duration + major-activity flag\
Slot set encoder (order-invariant) · Pools the activities in each slot with DeepSets or Set Transformer · Adds slot-level overlap features; same output for any row order\
Slot sequence transformer · 48 slot vectors + time-of-day position embeddings, lightweight encoder\
Masked slot prediction head · Multi-label; activity, slot or span masks\
Day embedding · Masked mean of the 48 slot states\
Study 1: representation · Probes and perturbation tests\
Study 2: routines · Clusters, stability, profiles\
Study 3: transfer · 2019 to sealed 2024 test

The slot set encoder is the main design contribution: reordering the rows within a slot cannot change its output, while moving activities to other slots can.

### 6.1 Two levels of representation

For each slot, every recorded activity is embedded from its activity code and supported attributes: location, duration, paid/unpaid status and major-activity indicator. The activity embeddings within the slot are pooled with a permutation-invariant operation, either mean or sum pooling as in DeepSets \[28\] or attention-based pooling as in the Set Transformer \[29\]. Supported timing and overlap information enters through activity attributes and slot-level overlap features. A lightweight transformer \[20\] then processes the 48 slot vectors with time-of-day position embeddings, and the day embedding is the masked mean of the 48 final slot states, excluding padded and missing slots; a learned \[CLS\] token and attention pooling are tested only as ablations.

*Diagram: Listing order changes a flattened input but not the set encoding (Figure 2. Why the slot is encoded as a set · illustrative example)*

Illustrative example: one half-hour slot (08:30 to 09:00) recorded with two activities\
Flattened transformer input\
Same slot, two listings\
TUS-BERT slot set encoder\
Listing A · 1. Cooking, 2. Childcare\
Listing B · 1. Childcare, 2. Cooking\
Cooking · Childcare\
Childcare · Cooking\
Two different inputs for the same slot\
Set: Cooking, Childcare · One unordered set · Same slot vector for A and B\
Listing order cannot change the output

A flattened model sees two different inputs for the same half hour, depending only on which activity the interviewer wrote first; the set encoder produces one slot vector either way, while the slot transformer still distinguishes 08:30 from 20:30.

**Matched baselines and ablations.** A flattened transformer, which lists every activity as a separate token with shared slot positions, is the direct baseline. Parameter counts and training budgets are matched as closely as the architectures allow and reported. Three ablations isolate design choices: no concurrency (major activity only), no positional information, and activity code only.

### 6.2 Self-supervised training

Three masking strategies are compared at matched masking budgets: individual-activity masking, whole-slot masking and contiguous-span masking \[21, 22\]. For a fully masked slot, activity identities and any fields that would reveal them are hidden, and the model predicts which activity codes are present using a multi-label objective \[30\]:

```latex
\mathcal{L} = -\sum_{s \in \mathcal{M}} \sum_{c=1}^{C} \left[ y_{s,c} \log \hat{p}_{s,c} + (1 - y_{s,c}) \log (1 - \hat{p}_{s,c}) \right]
```

where M is the set of masked slots, C the number of activity categories, y the true presence of category c in slot s, and p̂ the predicted probability. An auxiliary count or overlap objective will be added only if pre-processing shows those labels are reliable in both rounds. All models are scored on a shared task with identical hidden regions, reporting macro-averaged scores across categories and separate results for uncommon activities.

### 6.3 Baselines and representation checks

- **Baselines:** activity-duration vectors, time-of-day summaries, activity-transition counts, a recurrent (LSTM) encoder \[19\] and the flattened transformer; XGBoost \[36\] serves as a strong tabular classifier on engineered features.
- **Frozen-embedding probes:** a simple classifier on frozen embeddings tests what each representation retains \[38\], with control tasks to avoid over-reading results \[39\]. Two or three labels will be pre-registered after the pilot, for example highest education within a defined adult age range and usual principal activity status. Each label, and any field derived from it, is excluded from model inputs; for activity status, the paid/unpaid attribute is also tested for leakage.
- **Perturbation tests:** controlled changes keep total durations fixed while moving activities to other slots or changing which activities overlap. Embeddings should respond to these timing changes but stay fixed when the same within-slot rows are merely reordered.

**Consistency with official statistics.** Slots reconstructed by the model for masked diaries are aggregated with the official all-activities rule (30/k minutes per activity) and survey weights, and compared with participation rates and minutes computed from the true diaries. A representation that reconstructs individual slots well but distorts these population figures would be flagged, linking model quality to the statistics that policymakers actually use.

### 6.4 Feasibility pilot on a 6 GB GPU

Before scaling up, pre-processing and a small matched model comparison will be run to record sequence-length distributions, peak GPU memory, training throughput and elapsed time. These measurements set the batch size, precision and training budget.

**Table 7.** Planned model settings for a 6 GB GPU

| Component | Planned setting |
| --- | --- |
| Sequence | 48 slots per day; up to 3 activities per slot |
| Encoder size | Small (a few layers, hidden size around 256), fixed after the pilot |
| Precision | Mixed precision (PyTorch AMP) |
| Batch size | Set from pilot memory measurements; gradient accumulation if needed |
| Hardware | Laptop GPU with 6 GB; free cloud GPUs for final multi-seed runs |

## 7. Research methodology

The research is a quantitative, experimental study on secondary data. It runs in five phases; the encoder built in Study 1 is reused, frozen, in Studies 2 and 3.

*Diagram: Five phases: verified data first, then three studies that reuse one encoder (Figure 3. Research workflow · 5 phases, objectives O1–O4, hypotheses H1–H5)*

Phase 1. Data, harmonisation and pilot (O1) · Parse layouts, rebuild identifiers, reproduce published tables · 48-slot diaries, cross-round mapping, household splits, 6 GB GPU pilot\
Phase 2. Study 1: build and test TUS-BERT (O2) · Set-sequence encoder versus flattened transformer; three masking strategies · Reconstruction, frozen probes and perturbation tests (H1, H2, H3)\
Phase 3. Study 2: routine discovery (O3) · Cluster development embeddings; assign held-out diaries; compare with OM · Stability, coverage, weighted prevalence and time-of-day profiles (H4)\
Phase 4. Study 3: cross-round transfer (O4) · Train on 2019; test on sealed 2024; continued pre-training on 2024 pool · Transfer gap and change in routine prevalence (H5)\
Phase 5. Robustness, release and thesis · Seeds, clustered resampling, sensitivity analyses; optional ATUS check · Code, configurations, harmonisation rules; thesis writing

No model is trained until the data has been checked against the published tables, and every test set is fixed before the models that are scored on it are developed.

### 7.1 Research design

**Table 8.** Research design

| Element | Choice |
| --- | --- |
| Approach | Quantitative, experimental (controlled model comparison on held-out data) |
| Data | Secondary, anonymised, repeated cross-sections (TUS 2019 and 2024) |
| Unit of analysis | Person-day diary |
| Learning paradigm | Self-supervised pre-training, then frozen-embedding probes, clustering and transfer |
| Leakage control | Household (or first-stage unit) splits before fitting; labels excluded from inputs; sealed 2024 test set \[44\] |
| Uncertainty | Matched seeds; clustered resampling at household or sampling-unit level \[45\]; design-based estimates for population summaries \[46\] |
| Reproducibility | Fixed seeds, versioned code and harmonisation rules, logged configurations |

### 7.2 Study 2: routine discovery

Fit clustering (UMAP \[31\] for visualisation and HDBSCAN \[32\] or an alternative) on development embeddings, then apply a fixed assignment rule to held-out diaries. Compare the proposed embeddings with duration-based clustering and optimal matching on the same pre-specified subset, whose size is set from measured time and memory. Evaluate stability across resamples \[35\], report assignment coverage and unassigned cases, and show time-of-day profiles. Separation scores \[33, 34\] are reported only within their own distance space, never used to rank methods across different spaces. Each routine is summarised by weighted activity profiles and weighted prevalence, by gender, age group and rural/urban sector where counts allow, with design-aware uncertainty. The groups are described as research-derived routine types.

### 7.3 Study 3: transfer between survey rounds

Train and tune the source-only encoder and evaluation head on 2019 partitions. Evaluate them on held-out 2019 data and on a sealed 2024 test set. A separate, non-overlapping 2024 adaptation pool is set aside before model development. Source-only transfer is compared with continued self-supervised pre-training on that unlabelled pool \[42\]; domain-adversarial training \[41\] is an optional extra comparison. Hyperparameters are chosen from source validation data or a rule fixed in advance, never from target test feedback, and the amount of 2024 data used by each model is reported.

Changes in routine proportions between rounds are estimated with a common frozen encoder and a fixed assignment rule, with uncertainty intervals and sensitivity analyses for sample composition and harmonisation. A kernel two-sample test \[43\] gives a supplementary measure of overall shift. Differences between rounds may reflect behaviour, survey measurement or sample composition, and are interpreted accordingly.

## 8. Analysis plan and evaluation

Every hypothesis is tested with paired comparisons on common held-out data, using matched random seeds. Effect sizes and uncertainty from clustered resampling are reported separately from run-to-run (seed) variation.

### 8.1 Metrics and tests

**Table 9.** Hypotheses, primary metrics and statistical tests

| Hypothesis | Primary metric | Comparison and test |
| --- | --- | --- |
| H1 | Macro-averaged multi-label F1 on identical masked slots, overall and on slots with concurrent activities; results for uncommon activities | Set-sequence versus flattened transformer (matched parameters): non-inferiority overall, superiority on concurrent slots; paired clustered bootstrap |
| H2 | Frozen-probe macro-F1 and balanced accuracy, with control tasks | Activity versus slot versus span masking (matched budgets); paired clustered bootstrap |
| H3 | Change in embedding (cosine distance) under timing perturbations and under within-slot reordering | Set-sequence versus flattened model; Wilcoxon signed-rank tests on paired diaries |
| H4 | Assignment stability across resamples (adjusted Rand index), coverage, unassigned share, computing time | Non-inferiority to optimal matching (margin fixed in advance); superiority to duration clustering; same subset |
| H5 | 2024 test macro-F1 with confidence intervals; gap to the within-2019 reference | Gap estimated first; where significant, source-only versus continued pre-training on the 2024 pool; paired clustered bootstrap |

### 8.2 Evidence and interpretation

**Table 10.** Propositions and the evidence that will test them

| Proposition | Primary evidence |
| --- | --- |
| Timing and concurrency add information beyond duration and flattening | Paired baseline differences on common reconstruction tasks and frozen-embedding probes, with order and overlap controls |
| The representations support reproducible routine discovery | Assignment stability, coverage and interpretable time-of-day profiles on the shared evaluation sample |
| The representation transfers across rounds, and unlabelled adaptation may improve it | 2024 test macro-F1 and confidence intervals versus source-only results and the within-round reference |

Weak or inconsistent effects are reported as findings: they show which structures and tasks benefit from the added model complexity and which do not.

### 8.3 Tools

Python 3, PyTorch, scikit-learn, XGBoost, UMAP-learn and HDBSCAN for modelling; R TraMineR for the optimal-matching baseline; R survey (or Python equivalents) for design-based estimates.

## 9. Expected results and discussion

The outcomes below are expectations to be tested, not findings. Each says how a rejected hypothesis would still be informative.

### 9.1 Expected results

- **Representation (H1, H2).** The set encoder’s advantage should appear mainly in slots with concurrent activities, which make up about a third of activity records; elsewhere the two designs should perform similarly. Whole-slot or span masking should force the model to use context from neighbouring slots, because hiding a single activity lets the model read the other activities in the same slot. If the flattened model performs as well even on concurrent slots, simpler models are adequate for these diaries, which is itself useful evidence.
- **Timing and order (H3).** The test shows how strongly each model responds to genuine timing changes and how far the flattened baseline is distorted by the arbitrary order in which interviewers list activities.
- **Routines (H4).** Optimal matching is a mature, stable method, so matching its stability at much lower cost is the realistic target. International sequence studies found eight recurring daily patterns \[14\]; whether Indian diaries show similar types, or types specific to India such as split agricultural days, is an open empirical question.
- **Transfer (H5).** Profiling shows that concurrency is almost unchanged between rounds once measured comparably (Section 5.3), so the transfer gap may be small. National reports do show more participation in paid activities in 2024 \[2\], so some shift in routine prevalence is still expected. Either outcome is informative: a small gap shows the representation is stable across rounds, and a larger one tests the value of unlabelled 2024 data.

### 9.2 Discussion points

- **Methodological:** whether set-sequence self-supervised learning can serve as a scalable, reusable alternative to optimal matching for diary analysis.
- **Measurement:** how modelling concurrency relates to the debate on making women's overlapping unpaid and economic work visible \[4, 7, 8\].
- **Interpretation of change:** differences between 2019 and 2024 may come from behaviour, survey measurement or sample composition; the thesis separates these where the design allows.
- **Generalisability:** if time permits, the pipeline will be checked on the American Time Use Survey \[6\].

## 10. Significance, ethics and limitations

### 10.1 Significance

**Table 11.** Beneficiaries and contributions

| Beneficiary | Contribution |
| --- | --- |
| Computer science | A set-sequence self-supervised model for diaries with concurrent activities; controlled evidence on masking objectives and on what the representation preserves; a reproducible benchmark for routine discovery and cross-round evaluation |
| Official statistics (MoSPI/NSO) | Verified pre-processing and harmonisation rules for TUS 2019 and 2024; a scalable way to analyse future rounds |
| Policy | A national typology of daily routines that shows how paid, unpaid and care work are arranged across the day, relevant to SDG 5 (gender equality) and SDG 8 (decent work) |
| Other sectors | Time-of-day activity profiles for transport scheduling, household energy-demand modelling and lifestyle-health research |
| Research community | Pre-processing code, experiment configurations, harmonisation rules and aggregate results; model checkpoints where data terms and university review permit |

### 10.2 Questions about Indian society

Each routine type the model finds can be profiled by gender, age, sector, state, education and occupation, which turns the method into evidence about daily life. The results describe patterns, not causes, and are reported with survey weights at national, state and sector level.

**Table 12.** Questions about Indian society the research can address

| Theme | Example question | Breakdown | Study |
| --- | --- | --- | --- |
| Women's hidden work | How common is a "double day" of paid work packed around domestic and care work, and who most often does care at the same time as other work? | Gender, age, household type, sector | Study 2 |
| Time poverty | Whose days leave almost no free time? | Gender, presence of young children, sector | Study 2 |
| Work patterns | How common are split working days compared with one continuous block, and who works very early or late? | Industry, activity status, sector | Study 2 |
| Seasonal rhythms | Do rural routines follow agricultural seasons? | Survey quarter, sector, state | Study 2 |
| Children and youth | How do school, study, chores and paid work share children's days, and what do young people outside education and work do? | Age group, gender, sector | Study 2 |
| Older people | Do older people mainly rest, give care or keep working? | Age, gender, household type | Study 2 |
| Weekly rhythm | Who has a different routine at the weekend, and who has none? | Day of week, activity status | Study 2 |
| Wellbeing | How do sleep timing, leisure and socialising differ across groups? | Gender, age, sector, state | Study 2 |
| Change, 2019–2024 | Did the shift toward paid work change the shape of days or only total time, and which routine types grew or shrank? | All of the above | Study 3 |

### 10.3 Ethics and data governance

- The data is anonymised secondary data released by MoSPI for research; its data-use conditions will be followed and the raw microdata will not be redistributed.
- No attempt will be made to re-identify any household or person.
- Aggregate outputs will be checked for disclosure risk, especially for small groups.
- Institutional Ethics Committee review will be sought as per university procedures.

### 10.4 Limitations and scope

- **One day per person:** diaries describe routines but cannot establish causes or individual habits over time.
- **Recording rules:** recall error, the 10-minute threshold, the three-activity limit, incomplete diaries and limited overlap information can affect observed routines.
- **Two rounds:** change is measured between two points, 2019 and 2024.
- **Detail:** the sample design limits reliable estimates for small areas and small subgroups.
- **Out of scope:** synthetic diary generation and prediction of sensitive personal attributes are excluded from the core study.

## 11. Resources and work plan

### 11.1 Resources

**Table 13.** Resources

| Resource | Source | Cost |
| --- | --- | --- |
| TUS 2019 and 2024 unit-level data | microdata.gov.in (free registration) | Free |
| GPU computing | Personal laptop with 6 GB GPU; free cloud GPU tiers for final multi-seed runs | Free |
| Software | Python, PyTorch, scikit-learn, XGBoost, UMAP-learn, HDBSCAN, R TraMineR, R survey | Open source |
| Literature access | University library, arXiv, open-access versions | Institutional |

### 11.2 Work plan (Gantt chart)

*Chart: The three studies run back to back from month 7 to month 30 (Figure 4. Work plan (Gantt chart) · 36 months from registration)*

Months counted from PhD registration. Blue = the three studies; grey = preparation and writing.\
Month\
Focused literature review · Data checks and harmonisation · Synopsis and committee approval · Hardware and model pilot · Study 1: encoder and masking · Study 1: ablations and probes · Study 2: routine discovery · Study 3: cross-year transfer · Study 3: sensitivity analyses · Release code and materials · Thesis writing and submission

## 12. Conclusion

This research proposes TUS-BERT, a self-supervised model that treats the activities within each half-hour slot as a set and reads the slots of the day in order. Using India's Time Use Surveys of 2019 and 2024, three studies test whether this design improves diary representations, whether it yields stable and interpretable routines, and whether it transfers between survey rounds. Leakage-safe splits, matched baselines, sealed test sets and design-aware uncertainty make the conclusions defensible whichever way the hypotheses fall. The work needs only free secondary data and a 6 GB laptop GPU and fits a three-year programme.

## References

1. National Statistical Office (2020). *Time Use in India-2019*. Ministry of Statistics and Programme Implementation, Government of India.
2. National Statistical Office (2025). *Time Use in India, 2024* (report, March 2025). Ministry of Statistics and Programme Implementation, Government of India. [Link](https://mospi.gov.in/sites/default/files/publication_reports/TUS_Report_2024_28.03.2025F.pdf)
3. National Statistical Office (2025). *Time Use Survey (TUS), January 2024–December 2024*, unit-level data, DDI-IND-NSO-TUS-2024-24. National Data Archive, microdata.gov.in. [Link](https://microdata.gov.in/NADA/index.php/catalog/236)
4. Hirway, I. (2010). Time-use surveys in developing countries: An assessment. In R. Antonopoulos & I. Hirway (Eds.), *Unpaid Work and the Economy*. Palgrave Macmillan.
5. Gershuny, J. (2000). *Changing Times: Work and Leisure in Postindustrial Society*. Oxford University Press.
6. Hamermesh, D. S., Frazis, H., & Stewart, J. (2005). Data watch: The American Time Use Survey. *Journal of Economic Perspectives*, 19(1), 221–232.
7. Field, E., Pande, R., Rigol, N., Schaner, S., Stacy, E., & Troyer Moore, C. (2023). Measuring time use in rural India: Design and validation of a low-cost survey module. *Journal of Development Economics*, 164, 103105. https://doi.org/10.1016/j.jdeveco.2023.103105
8. Deshpande, A., & Kabeer, N. (2024). Norms that matter: Exploring the distribution of women's work between income generation, expenditure-saving and unpaid domestic responsibilities in India. *World Development*, 174, 106435. https://doi.org/10.1016/j.worlddev.2023.106435
9. Abbott, A. (1995). Sequence analysis: New methods for old ideas. *Annual Review of Sociology*, 21, 93–113.
10. Lesnard, L. (2010). Setting cost in optimal matching to uncover contemporaneous socio-temporal patterns. *Sociological Methods & Research*, 38(3), 389–419.
11. Gabadinho, A., Ritschard, G., Müller, N. S., & Studer, M. (2011). Analyzing and visualizing state sequences in R with TraMineR. *Journal of Statistical Software*, 40(4), 1–37.
12. Studer, M., & Ritschard, G. (2016). What matters in differences between life trajectories: A comparative review of sequence dissimilarity measures. *Journal of the Royal Statistical Society: Series A*, 179(2), 481–511.
13. Cornwell, B. (2015). *Social Sequence Analysis: Methods and Applications*. Cambridge University Press.
14. Vagni, G., & Cornwell, B. (2018). Patterns of everyday activities across social contexts. *Proceedings of the National Academy of Sciences*, 115(24), 6183–6188. https://doi.org/10.1073/pnas.1718020115
15. Vagni, G. (2020). The social stratification of time use patterns. *British Journal of Sociology*, 71(4), 658–679. https://doi.org/10.1111/1468-4446.12759
16. Ali, A., Bhaduri, E., & Choudhury, C. F. (2026, accepted). Comparing econometric and machine learning algorithms for modelling daily time-use patterns. *Transportmetrica A: Transport Science (in press)*.
17. Dube, R., Gautam, N., Banerjee, A., & Nagarajan, H. (2025). Hierarchical semi-Markov models with duration-aware dynamics for activity sequences. arXiv:2509.18414.
18. Karpekov, A., Iyer, A., Dhekane, S. G., Chernova, S., & Plötz, T. (2025; revised 2026). DISCOVER: Identifying patterns of daily living in human activities from smart home data. arXiv:2503.01733.
19. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
20. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.
21. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT*, 4171–4186.
22. Joshi, M., Chen, D., Liu, Y., Weld, D. S., Zettlemoyer, L., & Levy, O. (2020). SpanBERT: Improving pre-training by representing and predicting spans. *Transactions of the Association for Computational Linguistics*, 8, 64–77.
23. Ismail Fawaz, H., Forestier, G., Weber, J., Idoumghar, L., & Muller, P.-A. (2019). Deep learning for time series classification: A review. *Data Mining and Knowledge Discovery*, 33(4), 917–963.
24. Zerveas, G., Jayaraman, S., Patel, D., Bhamidipaty, A., & Eickhoff, C. (2021). A transformer-based framework for multivariate time series representation learning. *Proceedings of the 27th ACM SIGKDD Conference*, 2114–2124.
25. Wen, Q., Zhou, T., Zhang, C., Chen, W., Ma, Z., Yan, J., & Sun, L. (2023). Transformers in time series: A survey. *Proceedings of IJCAI-23*, 6778–6786. https://doi.org/10.24963/ijcai.2023/759
26. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *Proceedings of ICML*.
27. Yang, Z., Yang, D., Dyer, C., He, X., Smola, A., & Hovy, E. (2016). Hierarchical attention networks for document classification. *Proceedings of NAACL-HLT*, 1480–1489.
28. Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R., & Smola, A. (2017). Deep sets. *Advances in Neural Information Processing Systems*, 30.
29. Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019). Set Transformer: A framework for attention-based permutation-invariant neural networks. *Proceedings of ICML*, PMLR 97, 3744–3753.
30. Zhang, M.-L., & Zhou, Z.-H. (2014). A review on multi-label learning algorithms. *IEEE Transactions on Knowledge and Data Engineering*, 26(8), 1819–1837.
31. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426.
32. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD 2013*, LNCS 7819, 160–172.
33. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
34. Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 1(2), 224–227.
35. Hennig, C. (2007). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis*, 52(1), 258–271.
36. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD Conference*, 785–794.
37. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS Datasets and Benchmarks Track*.
38. Alain, G., & Bengio, Y. (2017). Understanding intermediate layers using linear classifier probes. *ICLR Workshop*.
39. Hewitt, J., & Liang, P. (2019). Designing and interpreting probes with control tasks. *Proceedings of EMNLP-IJCNLP*, 2733–2743.
40. Ben-David, S., Blitzer, J., Crammer, K., Kulesza, A., Pereira, F., & Vaughan, J. W. (2010). A theory of learning from different domains. *Machine Learning*, 79, 151–175.
41. Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., & Lempitsky, V. (2016). Domain-adversarial training of neural networks. *Journal of Machine Learning Research*, 17(59), 1–35.
42. Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. *Proceedings of ACL*, 8342–8360.
43. Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A. (2012). A kernel two-sample test. *Journal of Machine Learning Research*, 13, 723–773.
44. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
45. Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics*, 90(3), 414–427.
46. Lumley, T. (2004). Analysis of complex survey samples. *Journal of Statistical Software*, 9(8), 1–19.
47. Jean, N., Burke, M., Xie, M., Davis, W. M., Lobell, D. B., & Ermon, S. (2016). Combining satellite imagery and machine learning to predict poverty. *Science*, 353(6301), 790–794.
48. Daoud, A., Jordán, F., Sharma, M., Johansson, F., Dubhashi, D., Paul, S., & Banerjee, S. (2023). Using satellite images and deep learning to measure health and living standards in India. *Social Indicators Research*, 167(1–3), 475–505. https://doi.org/10.1007/s11205-023-03112-x
49. Tripathi, S. (2024). Predicting unpaid care work in India using random forest: An analysis of socioeconomic and demographic factors. *Social Policy and Society*.
50. Thapa, K., Al, Z. M. A., Lamichhane, B., et al. (2020). A deep machine learning method for concurrent and interleaved human activity recognition. *Sensors*.
51. Wang, X., Liu, J., Dong, G., et al. (2026). Modelling daily activity patterns from mobile phone location data via deep representation learning. Journal article.

*Entries 2, 3, 7, 8, 14–18, 25 and 48 were checked against publisher, repository, IJCAI and arXiv pages on 11 December 2026. Confirm the volume, page and DOI details of the remaining standard references in a reference manager (for example Zotero) before submission.*
