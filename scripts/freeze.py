"""Write FROZEN.json: SHA-256 of the table inputs and of every file under results/, plus the source-tree hashes.

    python -I scripts/freeze.py

The source-tree entries (pyKT, FINER) are copied from frozen/*.sha256 (their tree hash is the SHA-256 of the
per-file list; see "tree_hash_method"). The source outputs are the frozen outputs of the registered readings
from which scripts/extract_summaries.py derived results/ (results/SUMMARY_SOURCES.tsv).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TABLE_INPUTS = [
    "results/published_values.csv",
    "results/rerun/labels.csv",
    "results/keenkt/reproduction.csv",
    "results/keenkt/keenkt_minus_akt.csv",
    "results/keenkt/keenkt_minus_akt_seed_combinations.csv",
    "results/keenkt/contrastive_off.csv",
    "results/keenkt/paths.csv",
    "results/keenkt/own_answer_flip.csv",
    "results/finer/versions.csv",
    "results/finer/labels.csv",
    "results/denoisekt/absolute.csv",
    "results/denoisekt/baseline_bands.csv",
    "results/denoisekt/gains.csv",
    "results/ir_anchors/gains.csv",
    "results/audit/positive_controls.csv",
    "results/audit/in_network.csv",
    "results/audit/counts.csv",
    "results/audit/models.csv",
    "results/audit/ir_venue_models.csv",
    "results/unit/kcmask.csv",
    "results/unit/kcdedup.csv",
    "results/unit/keenkt_sibling_split.csv",
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    src = []
    for ln in (ROOT / "results" / "SUMMARY_SOURCES.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        k, rel, h = ln.split("\t")
        src.append({"key": k, "output": rel, "sha256": h})
    lists = {p.name: sha(p) for p in sorted((ROOT / "frozen").glob("*.sha256"))}
    nfiles = {p.name: len(p.read_text(encoding="utf-8").splitlines()) for p in sorted((ROOT / "frozen").glob("*.sha256"))}
    out = {
        "status": "final for submission; computed by scripts/freeze.py",
        "tree_hash_method": {
            "registered": False,
            "note": "The registration does not define a source-tree hash. The method below was fixed when this "
                    "repository was assembled (after all registered readings); it is stated here so that the values "
                    "can be recomputed.",
            "definition": "List every regular file of the tree after the exclusions, one line per file in sha256sum "
                          "format ('<sha256 hex>  ./<relative path>', LF line ends), lines sorted by path in C-locale "
                          "byte order. The tree hash is the SHA-256 of that list. The list itself is stored under "
                          "frozen/, so the tree hash equals the SHA-256 of the stored file.",
            "command_template": "find . \\( <pruned directories> -o -name __pycache__ \\) -prune -o -type f ! -name "
                                "'*.pyc' <file exclusions> -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum",
        },
        "source_trees": {
            "pyKT": {
                "version": "0.0.38 (setup.py; not a git checkout)",
                "upstream": "pykt-toolkit commit ccbaf37b07e3e7ff7b2415475b2faacb967d54ea",
                "local_changes": "patches/pykt_ccbaf37b.diff (4 files, one line each; 299 of the 303 hashed files are "
                                 "byte-identical to upstream)",
                "excluded": ["data/ (datasets)", "KC_Text_change/ (empty data folder)", "examples/ckpt_*/ (checkpoints)",
                             "run-output folders", "__pycache__/ and *.pyc",
                             "configs/data_config.json and its backups configs/data_config.json.bak_*"],
                "files": nfiles["pykt_tree.sha256"],
                "tree_sha256": lists["pykt_tree.sha256"],
                "file_list": "frozen/pykt_tree.sha256",
                "configs/data_config.json": {
                    "sha256": "807e2364f553fb1409c5b921338789e28b383cbfd6d483732ce8e923bf4e8f3a",
                    "note": "Dataset registry; extended during the project by adding entries only. Tree hash with this "
                            "file included (304 files): 5b4a60b6183efb361b45f7e84fc8be27e499c09418734e3e39f38228f5f4290f.",
                },
            },
            "FINER": {
                "version": "copy without .git metadata, so no commit id; README.md file time 9 December 2026",
                "readme_sha256": "5f61ba5e8fb0a682329eebfcbd09eedca547a5addc554f8fb6de9c3015da3ba8",
                "excluded": ["Data/ (bundled data, hashed separately below)", "__pycache__/ and *.pyc"],
                "files": nfiles["finer_tree.sha256"],
                "tree_sha256": lists["finer_tree.sha256"],
                "file_list": "frozen/finer_tree.sha256",
                "bundled_data": {
                    "files": nfiles["finer_data.sha256"],
                    "tree_sha256": lists["finer_data.sha256"],
                    "file_list": "frozen/finer_data.sha256",
                    "note": "Data/assist2009, 12 CSV files (not redistributed).",
                },
            },
            "KeenKT": {"version": "commit 911e4e46 (not redistributed)"},
            "DenoiseKT": {"version": "commit 2499805 (not redistributed)"},
        },
        "table_inputs": {
            "script": "scripts/make_tables.py",
            "files": {rel: sha(ROOT / rel) for rel in TABLE_INPUTS},
        },
        "results_files_note": "Files whose name ends in _posthoc or posthoc_eps_sensitivity.csv were added after "
                              "15 December 2026 (not registered; ARCHIVE.md, 'Additional offline checks (post hoc)').",
        "results_files": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
                          for p in sorted((ROOT / "results").rglob("*")) if p.is_file()},
        "source_outputs": {
            "note": "Frozen outputs of the registered readings, from which scripts/extract_summaries.py derives the "
                    "summary files. SHA-256 of the registered originals; public copies are shipped in frozen_outputs/ "
                    "(frozen_outputs/MANIFEST.tsv maps each copy to its original).",
            "public_copies_manifest_sha256": sha(ROOT / "frozen_outputs" / "MANIFEST.tsv"),
            "files": src,
        },
    }
    (ROOT / "FROZEN.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                      newline="\n")
    print(f"FROZEN.json: {len(out['table_inputs']['files'])} table inputs, {len(out['results_files'])} result files")


if __name__ == "__main__":
    main()
