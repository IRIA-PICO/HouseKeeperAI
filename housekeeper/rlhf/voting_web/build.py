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
    "help": "La persona pide ayuda{}.",
    "table_help": "La persona pide ayuda junto a la mesa.",
    "rest": "La persona está descansando{}.",
    "solo": "La persona está a lo suyo{}.",
    "walk": "La persona está andando por la casa.",
    "change": "La persona está{}. Más tarde se pone a andar.",
    "kitchen": "La persona está en la cocina, a lo suyo.",
    "window": "La persona está junto a la ventana.",
    "bookshelf": "La persona está mirando la estantería.",
}
PLACES = {"sofa": "junto al sofá", "armchair": "junto al sillón", "bed": "junto a la cama", "dining_table": "junto a la mesa",
          "bookshelf": "junto a la estantería", "window": "junto a la ventana", "kitchen_counter": "en la cocina",
          "fridge": "junto a la nevera"}


def text_for(scenario_id: str) -> str:
    for prefix in sorted(TEXTS, key=len, reverse=True):
        if scenario_id.startswith(prefix):
            place = next((f" {text}" for name, text in PLACES.items() if name in scenario_id), "")
            return "Al empezar: " + TEXTS[prefix].format(place)[0].lower() + TEXTS[prefix].format(place)[1:]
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
