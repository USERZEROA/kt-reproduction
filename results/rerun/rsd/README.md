# Deterministic reruns (RSD)

Registered reading: addendum 1f part 3 (1F-RSD-C7). Three cells were each run twice on RTX A5000 cards
with PyTorch's deterministic algorithms on and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

`pairs.csv`, one row per pair:

- `selected_state`: whether the selected model states of the two runs are bit-identical;
- `per_epoch_metrics`: whether training loss and validation AUC agree in every epoch at recorded precision;
- `class`: shown identical = both of the above; shown different = selected state or a registered metric
  differs in some epoch; unverified = state unreadable while the metrics agree, or a run missing;
- `earlier_same_seed_rerun_abs_dA`: |difference in full-input test AUC| between the first run and the
  earlier same-command rerun without deterministic mode (described only).

`counts.csv`: 3 shown identical, 0 shown different, 0 unverified.

Registered sentence (translated): "Of the three pairs rerun with deterministic switches, three are shown
identical (selected model state bit-identical, per-epoch training loss and validation AUC equal at
recorded precision), none is shown different and none is unverified; the cause of the earlier divergence
was not verified." The reading does not establish that the whole training trajectory is identical, and
the effect of the deterministic setting itself was not tested (that needs paired runs in normal and
deterministic mode on fixed cells, devices, software, initial values and batch order).
