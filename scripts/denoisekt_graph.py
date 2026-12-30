"""Write questions_concepts.pt, the graph that pyKT's DenoiseKT loads from the folder of a dataset.

A comment in pykt/models/denoisekt.py links a script that makes this file. We read that script and wrote this equivalent,
which needs no dense matrix. The file holds a sparse num_q x num_q tensor: row q has the value 1/n in the columns of the n
concepts that occur with question q in train_valid.csv or test.csv. Responses are not read.

python -I scripts/denoisekt_graph.py <pyKT folder> <dataset> [<dataset> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def column(series):
    return np.concatenate([np.array(s.split(","), dtype=np.int64) for s in series.astype(str)])


def graph(folder, num_q):
    questions, concepts = [], []
    for name in ("train_valid.csv", "test.csv"):
        df = pd.read_csv(folder / name, usecols=["questions", "concepts"])
        q, c = column(df["questions"]), column(df["concepts"])
        assert len(q) == len(c), name
        ok = (q >= 0) & (c >= 0)
        questions.append(q[ok])
        concepts.append(c[ok])
    pairs = np.unique(np.stack([np.concatenate(questions), np.concatenate(concepts)]), axis=1)
    count = np.bincount(pairs[0], minlength=num_q).astype(np.float32)
    values = (1.0 / count[pairs[0]]).astype(np.float32)
    return torch.sparse_coo_tensor(torch.from_numpy(pairs), torch.from_numpy(values), (num_q, num_q),
                                   check_invariants=True).coalesce()


def main():
    if len(sys.argv) < 3 or not (Path(sys.argv[1]) / "configs" / "data_config.json").is_file():
        sys.exit(__doc__)
    repo = Path(sys.argv[1])
    config = json.loads((repo / "configs" / "data_config.json").read_text(encoding="utf8"))
    for dataset in sys.argv[2:]:
        folder = repo / "data" / dataset
        tensor = graph(folder, config[dataset]["num_q"])
        torch.save(tensor, folder / "questions_concepts.pt")
        rows = len(torch.unique(tensor.indices()[0]))
        print(f"{dataset}: {tensor.shape[0]} questions, {rows} of them with concepts, {tensor.values().numel()} pairs", flush=True)


if __name__ == "__main__":
    main()
