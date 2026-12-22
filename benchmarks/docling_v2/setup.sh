#!/bin/sh
set -eu
: "${LAB:?set LAB to a new private directory}"
umask 077
unset PYTHONOPTIMIZE PYTHONPATH HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_ENDPOINT
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
mkdir "$LAB"
cp ./*.py ./*.lock ./*.sha256 "$LAB/"
cd "$LAB"
uv venv --python 3.12.15 env
uv pip sync --python env/bin/python --require-hashes --only-binary :all: requirements.lock
mkdir "$PWD/home"
export HOME="$PWD/home"
export HF_HOME="$PWD/hf" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=120
for s in 500m 2b; do
 rev=5c755096c2bda47ca448794fb842f758dd959a58
 if [ "$s" = 2b ]; then rev=1188de9c73d1944d15bbd03ea8691fffe9d1ac09; fi
 curl -fsSL "https://huggingface.co/api/models/ibm-granite/granite-docling-v2-$s/revision/$rev?blobs=true" > "$s.json"
done
env/bin/python provision.py > downloaded.log
sort weights.sha256 > expected.sorted
sort downloaded.log > actual.sorted
diff -u expected.sorted actual.sorted
mkdir vlm
for s in 500m 2b; do
 ln -s "$PWD"/hf/hub/models--ibm-granite--granite-docling-v2-"$s"/snapshots/* "$PWD/vlm/ibm-granite--granite-docling-v2-$s"
done
env/bin/docling-tools models download layout tableformer rapidocr --output-dir "$PWD/standard"
shasum -a 256 -c standard.sha256
env/bin/python corpus.py
