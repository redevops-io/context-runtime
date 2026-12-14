"""Fit the retrieval score→P(relevant) calibration map from a logged run.

Reads the JSONL the control plane writes when CR_CALIBRATE=1 and fits a per-method isotonic map, writing the artifact
the control plane loads at startup. Order-preserving, so it never reorders hits.

The map is saved for one tenant (its learned-state header's ``scope.tenant``): the control plane loads only a map fit
for the tenant that loads it, and only once an operator has approved it. Two kinds of deployment:

* one chat tenant (no ``CR_TENANTS``): leave out ``--tenant``. The tenant is ``CR_SHIM_MODEL_ID`` (default
  ``context-runtime``), and the files are ``librechat_calib_log.jsonl`` → ``CR_CALIBRATION_PATH`` when it is set (the
  path the control plane loads this tenant's map from), else ``librechat_calibration.json``;
* tenants from ``CR_TENANTS``: ``--tenant NAME``. The files are ``librechat_calib_log_NAME.jsonl`` →
  ``librechat_calibration_NAME.json``.

Usage:
    python -m context_runtime.scripts.fit_calibration \
        [--tenant NAME] [--log PATH] [--out PATH] [--min-samples N]
    python -m context_runtime.learning.admin approve <out> --by NAME --apply      # then restart the service

Defaults resolve under $CONTEXT_RUNTIME_HOME (or the platform state directory).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..integrations.calibration import CalibrationLog, fit_from_log
from ..platform_services import state_dir


def _home() -> Path:
    return state_dir()


def main(argv: list[str] | None = None) -> int:
    home = _home()
    ap = argparse.ArgumentParser(description="Fit retrieval score calibration from a log, for one tenant.")
    ap.add_argument("--tenant", default=None,
                    help="the CR_TENANTS tenant the map is for (default: the single chat tenant, CR_SHIM_MODEL_ID or "
                         "'context-runtime', with the unsuffixed file names)")
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default=None,
                    help="where to write the map (default: CR_CALIBRATION_PATH for the single chat tenant when set, else "
                         "librechat_calibration[_NAME].json under the state directory)")
    ap.add_argument("--min-samples", type=int, default=20,
                    help="methods with fewer pairs stay unfit (identity) rather than overfit")
    args = ap.parse_args(argv)

    sfx = f"_{args.tenant}" if args.tenant else ""
    tenant = args.tenant or os.getenv("CR_SHIM_MODEL_ID", "context-runtime")
    log_path = args.log or str(home / f"librechat_calib_log{sfx}.jsonl")
    # the single chat tenant's map is loaded from CR_CALIBRATION_PATH when it is set (control_plane/app.py); a CR_TENANTS
    # tenant's always from its own file under the state directory
    single = None if args.tenant else (os.getenv("CR_CALIBRATION_PATH") or "").strip() or None
    out = args.out or single or str(home / f"librechat_calibration{sfx}.json")

    log = CalibrationLog(log_path)
    rows = log.rows()
    if not rows:
        print(f"no calibration rows at {log_path} — run with CR_CALIBRATE=1 first")
        return 1
    cmap = fit_from_log(log, min_samples=args.min_samples)
    cmap.save(out, scope={"tenant": tenant})
    fitted = {m: c["n"] for m, c in cmap.to_dict().items()}
    print(f"read {len(rows)} rows; fitted per-method pairs: {fitted}")
    print(f"wrote {out} for tenant {tenant!r} (unapproved: the service loads it only after "
          f"`python -m context_runtime.learning.admin approve {out} --by NAME --apply` and a restart)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
