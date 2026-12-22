#!/bin/sh
set -eu
: "${LAB:?set LAB}" "${PYTHONPATH:?set kernel, RAG src and Context roots}"
cd "$LAB"
umask 077
unset PYTHONOPTIMIZE
export HF_HOME="$PWD/hf" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
test ! -e results
env/bin/python -I sources.py
export PYTHONPATH="$PWD/source:$PWD/source/src"
shasum -a 256 -c standard.sha256 > standard-check.log
while read -r size name digest; do
 actual=$(shasum -a 256 "vlm/ibm-granite--granite-docling-v2-$size/$name")
 test "${actual%% *}" = "$digest"
done < weights.sha256
for a in native standard 500m 2b; do
 env/bin/python bench.py "$a" >"$a.jsonl" 2>"$a.err"
done
env/bin/python validate.py >validation.jsonl
env/bin/python score.py >scores.jsonl
env/bin/python context_probe.py >context.log
env/bin/python adaptive.py >adaptive.jsonl
