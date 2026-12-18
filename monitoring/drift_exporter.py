"""Small read-only bridge from a local drift report to Prometheus."""
import json
import math
import os
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPORT = Path(os.environ.get("MLOPS_DRIFT_REPORT", "/reports/latest.json"))
FEATURES = ("type", "air_temperature_k", "process_temperature_k",
            "rotational_speed_rpm", "torque_nm", "tool_wear_min")


def exposition(path=REPORT):
    lines = ["# HELP mlops_drift_report_ready Valid local drift report available.",
             "# TYPE mlops_drift_report_ready gauge"]
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        features = report["features"]
        scenario = report["scenario"]
        if (report["schema_version"] != 1 or scenario not in {"baseline", "shifted", "external"}
                or report["reference_partition"] != "train"
                or len(features) != len(FEATURES)
                or {f["feature"] for f in features} != set(FEATURES)
                or not all(isinstance(report[k], int) and not isinstance(report[k], bool) and report[k] >= 100
                           for k in ("reference_rows", "window_rows"))
                or not all(isinstance(f["psi"], (int, float)) and not isinstance(f["psi"], bool)
                           and math.isfinite(f["psi"]) and f["psi"] >= 0 for f in features)):
            raise ValueError("Invalid report")
        stamp = datetime.fromisoformat(report["created_at_utc"])
        if stamp.tzinfo is None:
            raise ValueError("Timestamp requires UTC offset")
        epoch = stamp.timestamp()
        if not math.isfinite(epoch) or epoch > time.time() + 60:
            raise ValueError("Invalid report timestamp")
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError):
        lines.append("mlops_drift_report_ready 0")
        return "\n".join(lines) + "\n"
    lines.extend([
        "mlops_drift_report_ready 1",
        "# HELP mlops_drift_window_rows Rows in the last observation window.",
        "# TYPE mlops_drift_window_rows gauge",
        f'mlops_drift_window_rows {report["window_rows"]}',
        "# HELP mlops_drift_reference_rows Training-reference rows.",
        "# TYPE mlops_drift_reference_rows gauge",
        f'mlops_drift_reference_rows {report["reference_rows"]}',
        "# HELP mlops_drift_report_timestamp_seconds Last report time in Unix seconds.",
        "# TYPE mlops_drift_report_timestamp_seconds gauge",
        f"mlops_drift_report_timestamp_seconds {epoch:.6f}",
        "# HELP mlops_drift_scenario_info Most recent window scenario.",
        "# TYPE mlops_drift_scenario_info gauge",
        f'mlops_drift_scenario_info{{scenario="{scenario}"}} 1',
        "# HELP mlops_feature_drift_psi Population Stability Index against training reference.",
        "# TYPE mlops_feature_drift_psi gauge",
    ])
    for item in features:
        lines.append(f'mlops_feature_drift_psi{{feature="{item["feature"]}"}} {item["psi"]:.12g}')
    lines.extend(["# HELP mlops_feature_drift_high High heuristic drift (PSI >= 0.25).",
                  "# TYPE mlops_feature_drift_high gauge"])
    for item in features:
        lines.append(f'mlops_feature_drift_high{{feature="{item["feature"]}"}} {int(item["psi"] >= 0.25)}')
    return "\n".join(lines) + "\n"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        payload = exposition().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


if __name__ == "__main__":
    print("Read-only drift exporter listening on 8080", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
