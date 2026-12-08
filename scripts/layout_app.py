"""Serve the site editor and run the repository's inference CLI on CUDA."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit
from uuid import uuid4

import yaml


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "scripts" / "layout_web"
RESULTS = ROOT / "results"
JOBS = RESULTS / "layout_app"
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
ARTIFACT = re.compile(
    r"(?:best_layout\.png|layout_\d+\.png|best_layout_coordinates\.json|"
    r"layouts_summary\.json|scene\.yaml|inference\.log)"
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(folder, status, **fields):
    temporary = folder / "status.tmp"
    temporary.write_text(json.dumps({"status": status, **fields}), encoding="utf-8")
    temporary.replace(folder / "status.json")


def number(value, label, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number.")
    if not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{label} must be between {low} and {high}.")
    return value


def integer(value, label, low, high):
    value = number(value, label, low, high)
    if int(value) != value:
        raise ValueError(f"{label} must be a whole number.")
    return int(value)


def polygon(value, label, width, height):
    if not isinstance(value, list) or not 3 <= len(value) <= 500:
        raise ValueError(f"{label} needs 3 to 500 vertices.")
    points = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"Each {label.lower()} vertex needs an [x, y] pair.")
        points.append([number(point[0], "x", 0, width), number(point[1], "y", 0, height)])
    if points[0] == points[-1]:
        points.pop()
    area = sum(
        x * next_y - next_x * y
        for (x, y), (next_x, next_y) in zip(points, points[1:] + points[:1])
    )
    if len({tuple(point) for point in points}) != len(points) or abs(area) < 1e-6:
        raise ValueError(f"{label} must enclose an area and have distinct vertices.")
    return points


def normalize_scene(raw, canvas):
    """Place a site on the checkpoint's grid while preserving physical units."""
    if not isinstance(raw, dict) or not isinstance(raw.get("site", {}), dict):
        raise ValueError("Provide a scene with a site width and height.")
    size = raw.get("site", {})
    width = integer(size.get("width", canvas["width"]), "Site width", 1, canvas["width"])
    height = integer(size.get("height", canvas["height"]), "Site height", 1, canvas["height"])
    name = raw.get("name", "Custom site")
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        raise ValueError("Enter a scene name of 1 to 100 characters.")
    scene = {"name": name.strip(), "site": canvas, "obstacles": []}
    boundary = raw.get("boundary")
    if boundary is not None:
        scene["boundary"] = polygon(boundary, "Boundary", width, height)
    elif (width, height) != (canvas["width"], canvas["height"]):
        scene["boundary"] = [[0, 0], [width, 0], [width, height], [0, height]]
    cutouts = raw.get("cutouts", [])
    if not isinstance(cutouts, list) or len(cutouts) > 50:
        raise ValueError("Cutouts must be a list of at most 50 polygons.")
    scene["cutouts"] = [polygon(points, "Cutout", width, height) for points in cutouts]
    obstacles = raw.get("obstacles", [])
    if not isinstance(obstacles, list) or len(obstacles) > 50:
        raise ValueError("Obstacles must be a list of at most 50 rectangles.")
    for obstacle in obstacles:
        if not isinstance(obstacle, dict):
            raise ValueError("Each obstacle must define its center, width, depth, and height.")
        scene["obstacles"].append({
            "name": str(obstacle.get("name", "Obstacle"))[:100],
            "x": integer(obstacle.get("x"), "Obstacle x", 0, width),
            "y": integer(obstacle.get("y"), "Obstacle y", 0, height),
            "width": number(obstacle.get("width"), "Obstacle width", 0.01, width),
            "depth": number(obstacle.get("depth"), "Obstacle depth", 0.01, height),
            "height": number(obstacle.get("height"), "Obstacle height", 0, 1000),
        })
    return scene


class LayoutApp:
    def __init__(self, model, base_scene):
        self.model = model
        self.canvas = {key: int(base_scene["site"][key]) for key in ("width", "height")}
        self.scene = normalize_scene(base_scene, self.canvas)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cuda-inference")
        JOBS.mkdir(parents=True, exist_ok=True)
        for status_path in JOBS.glob("*/status.json"):
            if read_json(status_path)["status"] in {"queued", "running"}:
                write_status(status_path.parent, "failed", error="The server stopped before this run finished.")

    def submit(self, data):
        scene = normalize_scene(data.get("scene"), self.canvas)
        count = integer(data.get("count"), "Candidate count", 1, 64)
        seed = integer(data.get("seed"), "Seed", 0, 2**32 - 1)
        run_id = uuid4().hex
        folder = JOBS / run_id
        folder.mkdir()
        scene_path = folder / "scene.yaml"
        scene_path.write_text(yaml.safe_dump(scene, sort_keys=False), encoding="utf-8")
        write_status(folder, "queued", count=count)
        self.worker.submit(self.generate, folder, count, seed)
        return run_id

    def generate(self, folder, count, seed):
        write_status(folder, "running", count=count)
        command = [
            sys.executable, "-u", str(ROOT / "scripts" / "run_local_inference.py"),
            "--model", str(self.model), "--scene", str(folder / "scene.yaml"),
            "--output-dir", str(folder), "--device", "cuda",
            "--candidate-count", str(count), "--batch-size", str(min(count, 4)),
            "--top-k", str(min(count, 6)), "--seed", str(seed),
        ]
        environment = os.environ.copy()
        environment.setdefault("MPLBACKEND", "Agg")
        environment.setdefault("MPLCONFIGDIR", str(JOBS / ".matplotlib"))
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            environment.setdefault(variable, "4")
        try:
            with (folder / "inference.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                    check=True, timeout=300,
                )
            if not (folder / "layouts_summary.json").is_file():
                raise OSError("Inference exited without writing results.")
        except subprocess.TimeoutExpired:
            write_status(folder, "failed", error="Generation exceeded five minutes.")
        except (OSError, subprocess.CalledProcessError):
            write_status(folder, "failed", error="Generation failed. Open the inference log for details.")
        else:
            write_status(folder, "complete")

    @staticmethod
    def run_folder(run_id):
        if re.fullmatch(r"[0-9a-f]{32}", run_id):
            folder = JOBS / run_id
            parent = JOBS
        elif run_id.startswith("saved-") and re.fullmatch(r"[\w-]+", run_id):
            folder = RESULTS / run_id.removeprefix("saved-") / "inference"
            parent = RESULTS
        else:
            raise FileNotFoundError
        if not folder.is_dir() or not folder.resolve().is_relative_to(parent.resolve()):
            raise FileNotFoundError
        return folder

    def run(self, run_id):
        folder = self.run_folder(run_id)
        prefix = f"/api/runs/{run_id}/"
        status_path = folder / "status.json"
        status = read_json(status_path) if status_path.is_file() else {"status": "complete"}
        status["id"] = run_id
        if (folder / "inference.log").is_file():
            status["log"] = prefix + "inference.log"
        if status["status"] != "complete":
            return status
        summary_path = folder / "layouts_summary.json"
        summary = read_json(summary_path)
        status.update({
            "name": summary["scene_name"],
            "created": datetime.fromtimestamp(summary_path.stat().st_mtime, timezone.utc).isoformat(),
            "count": summary["candidate_layouts"],
            "valid": summary["valid_candidate_layouts"],
            "best": summary["best_num_buildings"],
            "mean": summary["mean_buildings"],
            "seed": summary["seed"],
            "summary": prefix + "layouts_summary.json",
            "coordinates": prefix + "best_layout_coordinates.json"
            if (folder / "best_layout_coordinates.json").is_file() else None,
            "scene": prefix + "scene.yaml" if (folder / "scene.yaml").is_file() else None,
            "layouts": [
                {
                    "rank": layout["rank"], "buildings": layout["num_buildings"],
                    "quality": layout["quality"],
                    "image": prefix + Path(layout["render_path"]).name,
                }
                for layout in summary["top_results"]
                if ARTIFACT.fullmatch(Path(layout["render_path"]).name)
                and (folder / Path(layout["render_path"]).name).is_file()
            ],
        })
        return status

    def library(self):
        run_ids = [path.parent.name for path in JOBS.glob("*/layouts_summary.json")]
        run_ids.extend(
            "saved-" + path.parent.parent.name
            for path in RESULTS.glob("*/inference/layouts_summary.json")
        )
        runs = []
        for run_id in run_ids:
            try:
                run = self.run(run_id)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if run["status"] == "complete":
                runs.append(run)
        return sorted(runs, key=lambda run: run["created"], reverse=True)


class RequestHandler(BaseHTTPRequestHandler):
    def send_payload(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send_payload(json.dumps(data).encode(), "application/json", status)

    def do_GET(self):
        route = urlsplit(self.path).path
        app = self.server.app
        try:
            if route in STATIC:
                filename, content_type = STATIC[route]
                self.send_payload((ASSETS / filename).read_bytes(), content_type)
            elif route == "/api/settings":
                self.send_json({"canvas": app.canvas, "scene": app.scene})
            elif route == "/api/runs":
                self.send_json(app.library())
            elif match := re.fullmatch(r"/api/runs/([\w-]+)(?:/([^/]+))?", route):
                run_id, filename = match.groups()
                if filename is None:
                    self.send_json(app.run(run_id))
                    return
                if not ARTIFACT.fullmatch(filename):
                    raise FileNotFoundError
                folder = app.run_folder(run_id)
                artifact = (folder / filename).resolve()
                if artifact.parent != folder.resolve():
                    raise FileNotFoundError
                content_type = {
                    ".png": "image/png", ".json": "application/json",
                    ".yaml": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8",
                }[artifact.suffix]
                self.send_payload(artifact.read_bytes(), content_type)
            else:
                raise FileNotFoundError
        except FileNotFoundError:
            self.send_json({"error": "This resource was not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        route = urlsplit(self.path).path
        if route not in {"/api/import", "/api/runs"}:
            self.send_json({"error": "This resource was not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Expected JSON input.")
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65_536:
                raise ValueError("Input must be between 1 byte and 64 KiB.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected an input object.")
            if route == "/api/import":
                if not isinstance(data.get("yaml"), str):
                    raise ValueError("Paste or upload a scene YAML file.")
                scene = yaml.safe_load(data["yaml"])
                self.send_json(normalize_scene(scene, self.server.app.canvas))
            else:
                run_id = self.server.app.submit(data)
                self.send_json({"id": run_id}, HTTPStatus.ACCEPTED)
        except yaml.YAMLError as error:
            message = getattr(error, "problem", None) or "Check the syntax."
            self.send_json({"error": f"Invalid YAML. {message}"}, HTTPStatus.BAD_REQUEST)
        except ValueError as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Trusted checkpoint. Defaults to the newest local best_model.zip.")
    parser.add_argument("--scene", type=Path, help="Checkpoint's original scene if its run config is unavailable.")
    parser.add_argument("--host", default="127.0.0.1", help="IPv4 address to listen on.")
    parser.add_argument("--port", type=int, default=8876)
    args = parser.parse_args()
    model = args.model or max(
        RESULTS.glob("*/models/best_model.zip"), key=lambda path: path.stat().st_mtime, default=None
    )
    if model is None or not model.is_file():
        parser.error("Provide --model with a local checkpoint path.")
    model = model.resolve()
    scene = args.scene
    if scene is None:
        config = (model.parent.parent if model.parent.name == "models" else model.parent) / "config.json"
        scene_value = read_json(config).get("scene") if config.is_file() else None
        if not scene_value:
            parser.error("Provide --scene with the checkpoint's original scene YAML.")
        scene = ROOT / scene_value
    with ThreadingHTTPServer((args.host, args.port), RequestHandler) as server:
        server.app = LayoutApp(model, yaml.safe_load(scene.read_text(encoding="utf-8")))
        address, port = server.server_address
        print(f"Site Plan Studio listening at http://{address}:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.app.worker.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
