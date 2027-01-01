"""Run provenance for F09/F10. No process-wide registry of sessions or uploads."""

from hashlib import sha256
import json

import pandas as pd


def provenance(run_id, frame, profile, results, report, charts):
    """Detect accidental mixing of runs, including uploads with matching aggregates."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Missing run identity.")
    content = {key: value for key, value in report.items() if key != "_origin"}
    schema = [(name, str(dtype)) for name, dtype in frame.dtypes.items()]
    digest = sha256(json.dumps(
        [run_id, schema, profile, results, content, charts], sort_keys=True, allow_nan=False
    ).encode())
    # Include ordered values and index. Names and types are covered by the schema.
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return {"run_id": run_id, "digest": digest.hexdigest()}
