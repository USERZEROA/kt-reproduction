# Structures loaded before the forward pass

The prefix audit perturbs the input sequence and compares predictions. Anything computed before the
forward pass and loaded from disk does not change with the perturbation, so a path through it is outside
the audit's reach unless the structure is recomputed from the perturbed input (paper, Section 4, "Blind
spots"). This list covers the audited pyKT models (both datasets, AS2009 and NIPS34) and FINER.
"Asset class" is the field `asset` of `models.csv` (registration: addendum 1e part 2, 1E-G4-6).

| Model | Structure loaded | Asset class | Counted in N_up | Note |
|---|---|---|---|---|
| GKT | concept transition graph (`gkt_graph_transition.npz`) | upstream | yes | rebuilt with pyKT's generator on the same split and id mapping; identical; SHA-256 at reading time equal to the binding record |
| DIMKT | question and concept difficulty tables (`questions_difficult_100.csv`, `skills_difficult_100.csv`) and the cached difficulty sequences | upstream | yes | same check as GKT |
| hcgKT | graph file | placeholder | no | placeholder file written by the audit script when the file is missing; it contains no answers, so the question-id path through it is inactive and a pass does not carry over to the upstream asset |
| cgmKT | graph file | placeholder | no | as hcgKT |
| DenoiseKT | question-concept adjacency (`questions_concepts.pt`) | unverified | no | file present in the data folder; its origin was not verified, so the model is not counted in N_up |
| FINER (not a pyKT model) | trend trie built from the training rows | not audited as a library model | - | measured through an adapter: `finer_adapter_s7.csv` (precomputed table vs table recomputed from the perturbed input) |

All other audited models load no structure besides their parameters (asset class `none`).
Dependence on other learners in the same batch is covered by check (f) only (`g6_described.csv` for the
UKT float32 / float64 comparison).
