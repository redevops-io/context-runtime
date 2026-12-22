# Document conversion smoke test

This Mac-only development harness accepts a fixed synthetic corpus. No customer files, shared index, hosted inference or application settings are needed. Run as an unprivileged user. Use a new private directory per run and allow space for the optional models. Provisioning uses public package and model hosts. Hugging Face offline flags during conversion are not network isolation.

From this directory with uv and an Apple Silicon Mac with the system supplemental Arial font, set PYTHONPATH to three absolute paths separated by colons. Use agentic-os e91da4079fa4e8160ffe6e6cf23bf411170cea26 at its root, redevops-rag 623b54b4939e44546f1f558add2619c972b681fe at src and context-runtime e658a115417e164165656c74398c3648bd210d76 at its root. Check out these commits in separate read-only source directories. Use Python 3.12.15. Keep model files, corpora and run outputs out of Git.

```sh
export LAB="$HOME/docling-smoke-01"
sh setup.sh
sh run.sh
cat "$LAB/scores.jsonl" "$LAB/context.log" "$LAB/adaptive.jsonl"
```

Provisioning checks exact snapshots and wheel hashes and verifies standard model assets against the observed digests. If any upstream file changed, stop and review revisions. No remote model code. Run sequentially. The fixture generator uses a fixed PDF timestamp and verifies the complete manifest digest before conversion. Outputs include PDF hashes, Markdown, structured exports, elapsed times and process peak RSS. To roll back, retire the disposable LAB directory. No default extractor or index changes.

The same RAG ingest and in-memory DuckDB cosine path uses deterministic hashed token presence for all arms. FTS extension installation is disabled. Results measure literal reference and amount presence and source rank on template documents. Ties may vary. This is not an evaluation of a production embedding model, correct field attribution or citations. A separate Context Runtime replay checks ingestibility, including a native source path. Adaptive numbers sum observed converter times on a no-text-layer rule and omit startup and routing overhead. They are estimates only.

Retain failed runs separately. Do not route arbitrary PDFs to this benchmark. Worker containment, resource enforcement, revocation, adversarial cases, multi-page structure, held-out queries and application review remain prerequisites for use outside synthetic development.
