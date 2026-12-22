# Release 0.7.5

An additive release on [0.7.4](release-0.7.4.md). Nothing changes for an existing caller: no default, dependency or
learning behaviour moves. The full list is in [CHANGELOG.md](../CHANGELOG.md).

## What is new

- **Optional Docling worker for PDFs without a text layer** (`context_runtime.ingest.docling`, `deploy/docling`). A host
  that opts in binds `AdaptiveExtractor(native, Worker(socket_path))`. The worker is asked only when the host's own native
  extractor reports `no_text_layer`. The worker is a separate, supervised POSIX process on a private Unix socket; the
  client sends PDF bytes only and checks the reply against the digest of those bytes, the model asked for and the
  parser. Setup, limits and the unqualified remote forwarding are described in [deploy/docling](../deploy/docling/README.md).
- **Native and Docling comparison harness** (`benchmarks/docling_v2`): 32 synthetic one-page PDFs; illustrative only.
- **Typed semantic quantities** and **outcome-contract composition** helpers for callers with preauthorized catalogs.

## Limits

- The client converts whole PDFs. A PDF that has a text layer on some pages and scanned images on others is not sent to
  the worker by `AdaptiveExtractor`; a host that needs those pages must route them itself.
- The worker's memory monitor samples child RSS; it is not a hard OS quota and does not see every Metal allocation.
- Model weights are not included. Review the model terms and third-party notices before redistributing them.
