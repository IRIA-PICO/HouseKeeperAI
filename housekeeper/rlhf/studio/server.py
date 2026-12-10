"""HouseKeeperAI Studio: a small local web server (standard library only) + a static HTML/JS front end.

    python -m housekeeper.rlhf.studio.server                      # http://127.0.0.1:8765
    python -m housekeeper.rlhf.studio.server --set data/rlhf/pilot --port 8765

The browser never learns which algorithm made a clip: it only receives video URLs named after random
trajectory ids, in a random left/right order chosen (and remembered) by the server.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from housekeeper.rlhf.analysis import learning_stats, preference_dna
from housekeeper.rlhf.pairs import load_meta
from housekeeper.rlhf.store import PROFILES, Store

STATIC = Path(__file__).parent / "static"
REWARD_MODELS = Path("models/rlhf")


class Studio:
    def __init__(self, set_dir: Path, store: Store):
        self.set_dir, self.store, self.name = set_dir, store, set_dir.name
        self.metas = {m["trajectory_id"]: m for m in load_meta(set_dir)}
        pairs_file = set_dir / "pairs.json"
        self.all_pairs = json.loads(pairs_file.read_text(encoding="utf-8")) if pairs_file.exists() else []
        self.pairs = [p for p in self.all_pairs if p["exclusion"] is None]
        self.pairs_by_id = {p["pair_id"]: p for p in self.pairs}
        scenarios = set_dir / "scenarios.json"
        self.scenarios = {s["id"]: s for s in json.loads(scenarios.read_text(encoding="utf-8"))} if scenarios.exists() else {}

    # --- API ------------------------------------------------------------- #
    def session(self, participant: str, profile: str, synthetic: bool = False) -> dict:
        item = self.store.next_presentation(self.name, participant, profile, self.pairs, synthetic)
        if item is None:
            return {"done": True, "answered": len(self.pairs), "total": len(self.pairs)}
        pair = self.pairs_by_id[item["pair_id"]]
        return {"done": False, "presentation_id": item["presentation_id"], "answered": item["answered"],
                "total": item["total"],
                "left": {"video": f"/media/videos/{item['left']}.mp4"},
                "right": {"video": f"/media/videos/{item['right']}.mp4"},
                "scenario_text": self.scenarios.get(pair["scenario_id"], {}).get("description", "")}

    def lab(self) -> dict:
        """Researcher view: it DOES reveal the behaviours. Do not use it with participants."""
        clips = []
        for m in self.metas.values():
            clips.append({"trajectory_id": m["trajectory_id"], "scenario_id": m["scenario_id"],
                          "behaviour_id": m["behaviour_id"], "video": f"/media/videos/{m['trajectory_id']}.mp4",
                          "actions": m["summary"]["action_counts"], "provenance": m["provenance"]["high_level"],
                          "summary": {k: m["summary"][k] for k in (
                              "mean_distance_to_person", "min_distance_to_person", "help_requests", "help_delivered",
                              "help_offers", "unwanted_offers", "behaviour_changes", "distance_travelled_m", "safety")},
                          "sequence": self._sequence(m["trajectory_id"])})
        return {"action_names": next(iter(self.metas.values()))["action_names"] if self.metas else [],
                "scenarios": list(self.scenarios.values()), "clips": clips}

    def _sequence(self, trajectory_id: str) -> list[int]:
        import numpy as np
        return [int(a) for a in np.load(self.set_dir / "trajectories" / f"{trajectory_id}.npz")["actions"]]

    def dna(self) -> dict:
        judgments = self.store.judgments()
        return {"source": "raw votes of real participants (no reward model yet)",
                "profiles": {p: preference_dna(judgments, self.pairs_by_id, p) for p in PROFILES}}

    def learning(self) -> dict:
        stats = learning_stats(self.store.judgments(), len(self.pairs))
        models = sorted(p.name for p in REWARD_MODELS.glob("reward_*")) if REWARD_MODELS.exists() else []
        stats["reward_models"] = ({"status": "trained", "models": models} if models else
                                  {"status": "not trained yet",
                                   "note": "Real feedback has to be collected first (phase 4)."})
        return stats

    def before_after(self) -> dict:
        return {"status": "waiting for the RLHF-trained policies",
                "slots": ["original PPO (ppo01)", "RLHF Independent", "RLHF Companion"]}


def make_handler(studio: Studio):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # quiet
            pass

        def _json(self, obj, status=200):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path):
            if not path.is_file():
                return self._json({"error": "not found"}, 404)
            size = path.stat().st_size
            start, end, status = 0, size - 1, 200
            match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if match:   # browsers need byte ranges to seek and loop videos
                if match.group(1):
                    start = int(match.group(1))
                    end = int(match.group(2)) if match.group(2) else size - 1
                else:
                    start = max(0, size - int(match.group(2)))
                end = min(end, size - 1)
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    self.wfile.write(f.read(end - start + 1))
            except (ConnectionAbortedError, BrokenPipeError):
                pass

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    return self._file(STATIC / "index.html")
                if url.path.startswith("/static/"):
                    return self._file(STATIC / Path(url.path).name)
                if url.path.startswith("/media/videos/"):
                    return self._file(studio.set_dir / "videos" / Path(url.path).name)
                if url.path == "/api/session":
                    return self._json(studio.session(query["participant"], query["profile"], query.get("synthetic") == "1"))
                if url.path == "/api/lab":
                    return self._json(studio.lab())
                if url.path == "/api/dna":
                    return self._json(studio.dna())
                if url.path == "/api/learning":
                    return self._json(studio.learning())
                if url.path == "/api/before_after":
                    return self._json(studio.before_after())
                if url.path == "/api/export.csv":
                    body = studio.store.to_csv().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv")
                    self.send_header("Content-Disposition", "attachment; filename=judgments.csv")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                return self._json({"error": "not found"}, 404)
            except (KeyError, ValueError) as error:
                return self._json({"error": str(error)}, 400)

        def do_POST(self):
            if urlparse(self.path).path != "/api/answer":
                return self._json({"error": "not found"}, 404)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                studio.store.answer(int(body["presentation_id"]), str(body["participant"]), body["choice"],
                                    body.get("response_ms"), bool(body.get("watched_fully")))
                return self._json({"ok": True})
            except (KeyError, ValueError, json.JSONDecodeError) as error:
                return self._json({"error": str(error)}, 400)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=Path("data/rlhf/pilot"))
    parser.add_argument("--db", type=Path, default=Path("data/rlhf/judgments.sqlite"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to let other computers on the network join")
    args = parser.parse_args()
    studio = Studio(args.set, Store(args.db))
    print(f"HouseKeeperAI Studio: http://{args.host}:{args.port}  ({len(studio.pairs)} pairs in {args.set})")
    ThreadingHTTPServer((args.host, args.port), make_handler(studio)).serve_forever()


if __name__ == "__main__":
    main()
