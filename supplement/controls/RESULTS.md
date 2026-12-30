# Post hoc results

## Internal controls

Each variant–profile pair requires every designated edit to cross in every condition. The valid-output calculation includes unselected positions. The scored calculation also requires that the input changed in the compared row and that both states selected the position. The historical archive does not contain the matched masks and coordinates.

| Evidence | Complete positive pairs / 12 | Primary crossings / 156 | Below | Unmeasured | Truncation crossings / 60 | References passing / 8 |
|---|---:|---:|---:|---:|---:|---:|
| Historical valid outputs | 12 | 156 | 0 | 0 | 60 | 8 |
| Synthetic, original valid outputs | 12 | 156 | 0 | 0 | 60 | 8 |
| Synthetic, original masked adapter | 12 | 156 | 0 | 0 | 60 | 8 |
| Synthetic, original native scorer | 12 | 156 | 0 | 0 | 60 | 8 |
| Synthetic, distributed valid outputs | 12 | 156 | 0 | 0 | 60 | 8 |
| Synthetic, distributed masked adapter | 12 | 156 | 0 | 0 | 60 | 8 |
| Synthetic, distributed native scorer | 12 | 156 | 0 | 0 | 60 | 8 |

Complete historical localization at scored positions is available for 0/12 pairs. Unknown localization does not establish that an effect was confined to excluded positions. Historical control counts and the decision rule for a trained audit remain unchanged.

The following columns count required check–condition crossings. For truncation the last column shows observed conditions, including those for shifted simpleKT, which has no positive truncation requirement. The two-block KeenKT hybrid appears only in the internal controls.

| Profile | Control | Required | Historical valid | Synthetic valid | Synthetic scored | Distributed scored | Additional synthetic checks | Truncation / 6 |
|---|---|---|---:|---:|---:|---:|---|---:|
| assist2009 | akt_shift1 | abd | 18/18 | 18/18 | 18/18 | 18/18 | none | 6 |
| assist2009 | simplekt_shift1 | b | 6/6 | 6/6 | 6/6 | 6/6 | none | 0 |
| assist2009 | dkt_bidir | abd | 18/18 | 18/18 | 18/18 | 18/18 | none | 6 |
| assist2009 | keenkt_original | ab | 12/12 | 12/12 | 12/12 | 12/12 | d 6/6 | 6 |
| assist2009 | keenkt_gatefix | ab | 12/12 | 12/12 | 12/12 | 12/12 | d 6/6 | 6 |
| assist2009 | keenkt_zpfix | ab | 12/12 | 12/12 | 12/12 | 12/12 | d 6/6 | 6 |
| nips_task34 | akt_shift1 | abd | 18/18 | 18/18 | 18/18 | 18/18 | none | 6 |
| nips_task34 | simplekt_shift1 | b | 6/6 | 6/6 | 6/6 | 6/6 | none | 0 |
| nips_task34 | dkt_bidir | abd | 18/18 | 18/18 | 18/18 | 18/18 | none | 6 |
| assist2015 | keenkt_original | ab | 12/12 | 12/12 | 12/12 | 12/12 | d 6/6 | 6 |
| assist2015 | keenkt_gatefix | ab | 12/12 | 12/12 | 12/12 | 12/12 | d 6/6 | 6 |
| assist2015 | keenkt_zpfix | ab | 12/12 | 12/12 | 12/12 | 12/12 | d 6/6 | 6 |

Across 312 primary synthetic batch records, the first maximum crossed at an excluded position in 74 original and 74 distributed records. A maximum on an excluded slot does not rule out a separate selected crossing. The adapter and scorer disagreed on 0 original and 0 distributed selected threshold decisions. The two replay versions had 0 different check–condition classifications. Their complete synthetic control CSVs were byte-identical.

See the complete condition and comparison counts in [pairs.csv](pairs.csv), [original.csv](original.csv), [candidate.csv](candidate.csv) and [archive.csv](archive.csv). The condition columns include every measured check, including disagreements with expectations.

## Fitted validation

Of 741 fold-zero rows and 52,825 selected positions in ASSISTments 2009, the fixed prefix contained 20 batches, 320 rows and 23,203 selected positions. It included 51 full and 269 padded rows. The 297 eligible rows supplied 891 cut draws per main edit. This is a deterministic prefix from one fold and one existing fit per family.

Each cell below counts edited row–cut pairs with a selected crossing over those with a common selected comparison. The final column uses one edited row in each eligible batch. A history crossing is desirable. Other crossings indicate sensitivity to the specified edit.

| Inference path | a | b | c | d | e | b alone |
|---|---:|---:|---:|---:|---:|---:|
| akt | 0/891 | 222/891 | 811/891 | 0/891 | 0/891 | 7/20 |
| akt_shift1 | 890/891 | 891/891 | 879/891 | 890/891 | 890/891 | 20/20 |
| keenkt_causal | 0/891 | 222/891 | 886/891 | 0/891 | 0/891 | 7/20 |
| keenkt_gatefix | 874/891 | 888/891 | 887/891 | 839/891 | 888/891 | 20/20 |
| keenkt_original | 891/891 | 890/891 | 885/891 | 888/891 | 888/891 | 20/20 |
| keenkt_zpfix | 891/891 | 890/891 | 885/891 | 887/891 | 889/891 | 20/20 |

The next table counts selected position comparisons for b. The first and later columns partition the main comparison. The end probes are separate.

| Inference path | All b | First slots | Later slots | Targets away from uncertain edges | Full row end | Padded row end |
|---|---:|---:|---:|---:|---:|---:|
| akt | 264/1,155 | 0/891 | 264/264 | 264/1,155 | 9/60 | 48/317 |
| akt_shift1 | 1,155/1,155 | 891/891 | 264/264 | 1,155/1,155 | 60/60 | 317/317 |
| keenkt_causal | 264/1,155 | 0/891 | 264/264 | 264/1,155 | 9/60 | 48/317 |
| keenkt_gatefix | 1,151/1,155 | 887/891 | 264/264 | 1,151/1,155 | 57/60 | 316/317 |
| keenkt_original | 1,154/1,155 | 890/891 | 264/264 | 1,154/1,155 | 57/60 | 317/317 |
| keenkt_zpfix | 1,154/1,155 | 890/891 | 264/264 | 1,154/1,155 | 17/60 | 317/317 |

The largest factual repeat gap was 0. The largest selected readout difference was 0. The full [validation table](validation.csv) gives the number of changed rows, excluded slots, maxima, coverage and invalid batches for each path. Slot totals can exceed cut counts. A b crossing on a later slot can reflect earlier copies of the answer. The one-row comparison isolates that row's edit but can still change multiple sibling slots.

For default AKT and KeenKT with both repairs, the main b crossings occur only at later slots of the same question. Shifted AKT, the original KeenKT path and both single repairs also respond at first slots. The history probe c responds in all six paths. Within this validation prefix every compared valid slot was selected. The artificial masks above test the distinction when the two sets differ.

The [earlier validation probes](earlier_validation.csv) found a, b, d and e responses in every original KeenKT run and none of these responses in the runs with both repairs. In that study b flipped only the cut slot in each eligible row. Its prefix checks a, d and e could include position zero. Here b changes the whole question occurrence and uses shifted scoring. The run budget, fits, intervention and unit of reporting differ. The new b result cannot overturn the earlier count.

Path changes on fixed weights are diagnostic. Differences between the single repairs do not decompose the effect of retraining. The two-block hybrid controls and the fitted four-block release configuration answer different questions.

## Inputs computed before scoring

| Historical FINER adapter on ASSISTments 2017 | Fixed trends | Rebuilt trends |
|---|---:|---:|
| as_built | 0/939 | 890/939 |
| rerandomised | 0/939 | 890/939 |

Each denominator counts exposed cut draws in one mode under the earlier rule. Draws recur across modes. This comparison does not localize every crossing to historical selected positions. See [cache.csv](cache.csv) for both datasets and the disabled-reuse comparison.

In the artificial training-view check, flipping the last valid response changed 16/16 entries at the start of the augmented response streams. Holding the factual inputs fixed and replacing only the augmentation moved 0/406 selected inference outputs across threshold. This comparison says nothing about the effect of training with the auxiliary objective.

The data-free lookup example in [timing.json](timing.json) contrasts cached, rebuilt and disabled reuse. With artificial scoring masks it also exhibits both an excluded-only change and a selected crossing below a larger excluded maximum.

The earlier [library counts](coverage.csv) come from two native batches per dataset with one initialization seed in two modes. On each dataset, 27 of 32 models met the native criterion and 26 met the same-implementation restriction. The difference is DIMKT. The native identifier edit recomputed difficulty features while the tensor edit held them fixed. No historical pass count was revised.
