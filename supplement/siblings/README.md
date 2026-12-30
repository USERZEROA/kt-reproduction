# Repeated records in FINER's file, and other values from the text

These checks are post hoc. They cover values that the paper prints in its text and in no table.

    python -I -B supplement/siblings/text_values.py --check

This command reads files of this package and finishes in less than a second. `tests/run_tests.sh` runs it as well.

## Repeated records

FINER bundles an ASSISTments 2009 file with one record per skill and no question ids. AKT's repository holds the same records with question ids. `finer_rows.py` matches the learners of the two copies and counts, in FINER's own split, the records that repeat the question before them under another skill.

    git clone https://github.com/hyLiu1994/FINER finer
    git -C finer checkout cdc5dc6684cec30cd1f531a5f8416be0b196c994
    git clone https://github.com/arghosh/AKT akt
    git -C akt checkout 01b7e8d7d7c862cabc9467108e3e7f2555653a88
    python -I -B supplement/siblings/finer_rows.py finer/Data/assist2009 akt/data/assist2009_pid --out finer_rows.json

`finer_rows.json` is the output of 23 December 2026, with the SHA-256 of the six input files. Both copies hold 4,151 learners and 325,637 records. In AKT's copy 51,052 records repeat the previous question under another skill, and all of them have the same answer as the record before.

| FINER's files | Records | Repeats | Share |
|---|---:|---:|---:|
| test | 101,419 | 16,010 to 16,031 | 15.8% |
| training and validation (fold 1) | 224,218 | 35,021 to 35,042 | 15.6% |

The counts are ranges because a few learners with short histories cannot be told apart.

## Files

| File | Content |
|---|---|
| `finer_rows.py`, `finer_rows.json` | The count above. |
| `published_question_level.csv` | AUC of DKT, DKVMN and SAKT on ASSISTments 2009 in FINER's Table I and in pyKT's Table 2, by question and by concept (KC). |
| `text_values.py` | Recomputes the values and names the source file of each. |
| `SHA256SUMS` | Digests of the other files in this folder. |
