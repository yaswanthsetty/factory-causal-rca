# Feasibility of a top-three dropout warning

A condition is positive when at least one manipulated cause appears in the original CausTR top three and is absent from the altered top three. Other causes can remain. A score decrease alone does not qualify. We count a recording or scenario once when any of its conditions qualifies.

| Observation loss | Positive conditions / tested | Distinct positive recordings / tested | Distinct positive scenarios / tested |
| --- | ---: | ---: | ---: |
| All | 164 / 2,316 | 74 / 83 | 16 / 17 |
| Complete | 131 / 193 | 74 / 83 | 16 / 17 |
| Seeded window | 30 / 1,930 | 3 / 83 | 2 / 17 |
| Most recent window | 3 / 193 | 3 / 83 | 2 / 17 |

The two window placements identify the same three recordings: coolant scenario 28 run 5 and probe scenario 7 runs 2 and 3. Hence 33 of 2,123 window conditions qualify. Repeated seeds on one recording supply little evidence for performance on new faults. The 74 recordings include positives under deliberately complete deletion. This frequency describes the selected benchmark, not field failure prevalence.

A simple complete-channel availability warning merits an exploratory baseline if the application knows which channels should report. For temporary loss, the positive cases span only two scenarios. Collect additional independently labeled scenarios before training or claiming a validated warning. Evaluate caught losses and false alerts on separate scenarios using only evidence available at diagnosis. Quiet change-only channels can represent stable values.

With the study archive, reproduce these counts from the repository root:

```sh
python paper/check_warning.py --archive path/to/research_archive
```

The analysis covers the 193 primary run–target pairs with the original manipulated-variable labels. The lower-priority comparison group kept all truth ranks fixed and is outside this denominator.

## Complete-signal-loss warning

At the recorded diagnosis time, the replay flags any monitored signal with zero retained updates since recording began. For each scenario, the inventory consists of the non-alarm channels that reported by diagnosis in every unchanged fault recording from the other scenarios. We used all 100 reference recordings across 19 scenarios to construct these separate inventories. The held-out scenario contributes no reference recordings to its own inventory. The warning uses channel availability alone. The known causes and original and altered rankings are used afterward to score the alert.

| Evaluation unit | Caught dropout | Missed dropout | Alert without dropout | Quiet without dropout |
| --- | ---: | ---: | ---: | ---: |
| Complete removal | 20 | 111 | 61 | 1 |
| Seeded window | 0 | 30 | 20 | 1,880 |
| Most recent window | 0 | 3 | 2 | 188 |
| All altered conditions | 20 | 144 | 83 | 2,069 |
| Unchanged recordings, counted once | 0 | 0 | 1 | 82 |

Under complete removal, the warning caught **20/131 (15.3%)** dropouts. It also fired in **61/62 (98.4%)** cases where the original top-three causes stayed in the top three. Of the 81 alerts under complete removal, 61 (75.3%) were false alerts for the ranking outcome. A channel can genuinely be absent while the ranking still retains the cause.

Across all altered conditions the catch rate was 20/164 (12.2%) and the false-positive rate was 83/2,152 (3.9%). The pooled rate is dominated by windowed conditions, including ten placements per run–target pair. It does not estimate a factory alert rate. The unchanged-recording check produced one alert in 83 recordings (1.2%).

Each inventory contained 41 or 42 channels. The unchanged alert came from `TL_Locked` in coolant scenario 27, run 4. As an independent check, we regenerated all 2,316 altered CSVs, matched each file to its archived SHA-256, and counted alerts directly from its rows. All four outcome counts matched in each loss group.

Keep the warning as a channel-availability indicator. Its coverage excludes signals that report only in some operating states, and a single early update is enough to keep a channel marked present. The low catch rate and frequent alerts on stable top-three outcomes under complete removal give little support for using it to judge the ranking.

Reproduce the table from the study archive and the extracted causRCA recordings:

```sh
python paper/evaluate_warning.py --archive path/to/research_archive --raw path/to/data/raw
```
