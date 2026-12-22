# Optional document worker · development

The standard desktop extractor and installer remain unchanged. Configure an explicit worker only for a trusted source and one custody boundary. This is an optional POSIX process, with no network listener. Its Python environment is separate from the client. Do not run as root or point a desktop installation at an untrusted socket. Use a dedicated unprivileged user, protected model files, denied network egress and a private runtime directory. The process monitor samples combined child RSS. It is not a hard OS memory quota and does not account for all Metal allocations. Use host controls in addition to the monitor.

Use the pinned Apple Silicon environment and model artifacts from [the smoke setup](../../benchmarks/docling_v2/README.md). Review rights before redistribution. Set LAB to that private absolute directory and run from the Context Runtime checkout. The following are illustrative development settings for the 500M profile, not capacity guarantees.

```sh
umask 077
mkdir "$LAB/run"
PYTHONPATH="$PWD" "$LAB/env/bin/python" -B deploy/docling/service.py \
  --root "$LAB" --socket "$LAB/run/pdf.sock" --model 500m \
  --memory-mib 4096 --jobs 1 --seconds 45 --pages 8
```

Select standard or 2b explicitly on a separate socket for comparisons. Choose per-slot memory and concurrency from hardware availability, leave accelerator and system headroom, and measure with representative pages. The process verifies model files before binding. A slot loads lazily, retains its converter, rejects excess requests, and is discarded after failure or caller disconnect. Stop with SIGTERM and wait for socket removal. After abrupt supervisor loss, ensure the old supervisor and its children exited before removing a stale socket and starting again. No client retry is implicit.

For a separately operated host run the same service there. Forward only its socket using an already authorized SSH identity, verified host keys and private directories at both ends. For example, set LOCAL_SOCKET and REMOTE_SOCKET to absolute paths and WORKER_HOST to an existing SSH alias.

```sh
ssh -N -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes \
  -L "$LOCAL_SOCKET:$REMOTE_SOCKET" "$WORKER_HOST"
```

Only configure this when source egress to that host is permitted. No remote route is discovered automatically. Host isolation, endpoint policy and source authorization remain the operator's responsibility. Remote forwarding has not been qualified.

Use context_runtime.ingest.docling.AdaptiveExtractor with a native callback returning Conversion and an optional Worker(socket_path). Supply admitted bytes in RawAsset.data with application/pdf, no path and no inline text. The callback must use the existing bounded extractor. Map its explicit no_text_layer result only. Success, unavailable parser, permission denial, malformed data and exhausted limits must retain their native outcomes. The existing ingest_corpus interface receives the plain text view. Use convert for the full DoclingDocument and retain source identity, revision, parser identity and access scope together. The digest binds the bytes, not the user's permissions. The output is untrusted evidence. Validate elements and original source references before indexing. Never infer financial correctness from conversion success.

To disable, remove the optional Worker binding and stop the service. No production integration is configured.
