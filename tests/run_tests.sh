#!/usr/bin/env bash
# Core aggregate checks. Optional reader suites have a separate runner.
#   tests/run_tests.sh                    repository checks 1-6 (standard library only): hashes, tables, re-extraction
#                                         of the extraction subset, selected decisions, post hoc replay and examples,
#                                         then the rows and values of the current paper (scripts/paper_rows.py --check)
#                                         and the post hoc values of its text (supplement/siblings/text_values.py --check)
#   tests/run_tests.sh --audit-fixtures   also the audit's synthetic fixtures (needs numpy and torch)
#   tests/run_tests.sh --src <dir>        re-extract from the registered originals instead (for their holder)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
command -v "$PY" > /dev/null || PY=python3
SRC=""; AUDIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --src) SRC="$2"; shift 2;;
    --audit-fixtures) AUDIT=1; shift;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
rc=0
if [ -n "$SRC" ]; then "$PY" -I -B -X utf8 "$HERE/tests/test_repo.py" --src "$SRC" || rc=1
else "$PY" -I -B -X utf8 "$HERE/tests/test_repo.py" || rc=1; fi
"$PY" -I -B -X utf8 "$HERE/scripts/check_supplement.py" || rc=1
"$PY" -I -B -X utf8 "$HERE/scripts/paper_rows.py" --check || rc=1
"$PY" -I -B -X utf8 "$HERE/supplement/siblings/text_values.py" --check || rc=1
if [ "$AUDIT" = 1 ]; then
  echo "== audit fixtures (study/kt19c_audit.py --fixtures)"
  bash "$HERE/run_audit.sh" --fixtures || rc=1
fi
exit $rc
