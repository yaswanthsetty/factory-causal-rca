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
