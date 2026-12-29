"""Collect the clips and pairs of one or more sets for the public voting site.

    python housekeeper/rlhf/voting_web/build.py data/rlhf/pilot [data/rlhf/<new set> ...]

Copies only the clips used by askable pairs to public/v/ and writes src/data.json (server side) with pair ids,
scenario and a neutral Spanish description. Behaviour ids, contrasts and trajectories are never copied.
Add a new set by listing it after the old ones and publishing again; votes already stored are kept.
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
TEXTS = {   # by scenario family: only how the clip starts, never what the robot should do
    "help": "Al empezar, la persona está pidiendo ayuda.",
    "table_help": "Al empezar, la persona está junto a la mesa y pide ayuda.",
    "rest": "Al empezar, la persona está descansando.",
    "solo": "Al empezar, la persona está ocupada con algo suyo.",
    "walk": "Al empezar, la persona está andando por la casa.",
    "change": "Al empezar, la persona está quieta en un sitio. Más tarde se pone a andar.",
    "kitchen": "Al empezar, la persona está en la cocina con sus cosas.",
    "window": "Al empezar, la persona está junto a la ventana.",
    "bookshelf": "Al empezar, la persona está mirando la estantería.",
}


def text_for(scenario_id: str) -> str:
    for prefix in sorted(TEXTS, key=len, reverse=True):
        if scenario_id.startswith(prefix):
            return TEXTS[prefix]
    raise SystemExit(f"No Spanish text for scenario '{scenario_id}': add its prefix to TEXTS in {__file__}")


def main(sets: list[str]) -> None:
    pairs, videos = [], {}
    for folder in map(Path, sets):
        for p in json.loads((folder / "pairs.json").read_text(encoding="utf-8")):
            if p["exclusion"] is not None:
                continue
            for t in (p["trajectory_a"], p["trajectory_b"]):
                videos[t] = folder / "videos" / f"{t}.mp4"
            pairs.append({"set": folder.name, "id": p["pair_id"], "scenario": p["scenario_id"],
                          "a": p["trajectory_a"], "b": p["trajectory_b"], "text": text_for(p["scenario_id"])})
    if len({p["id"] for p in pairs}) != len(pairs):
        raise SystemExit("Duplicate pair ids between sets")
    missing = [str(v) for v in videos.values() if not v.is_file()]
    if missing:
        raise SystemExit("Missing clips:\n" + "\n".join(missing))
    out = HERE / "public" / "v"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.mp4"):
        if old.stem not in videos:
            old.unlink()
    for name, source in videos.items():
        target = out / f"{name}.mp4"
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            shutil.copyfile(source, target)
    (HERE / "src" / "data.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(v.stat().st_size for v in videos.values()) / 1e6
    print(f"{len(pairs)} pairs, {len({p['scenario'] for p in pairs})} scenarios, {len(videos)} clips ({size:.0f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["data/rlhf/pilot"])
