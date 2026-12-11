"""采集 KPL 官方接口的整赛季对局 JSON。"""
import argparse
import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from hok.config import Paths, ensure_dirs
from hok.hok_api import HokApiClient, HokApiError, extract_video_urls


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True, help="league_id，来自 leagues/open")
    ap.add_argument("--limit", type=int, default=0, help="最多采集多少局；0 = 全部")
    args = ap.parse_args()

    ensure_dirs()
    client = HokApiClient(args.league)
    try:
        matches = client.list_matches()
    except HokApiError as exc:
        print(f"拉取大场失败: {exc}", file=sys.stderr)
        return 2

    index_path = Paths.RAW / "matches.jsonl"
    with index_path.open("w", encoding="utf-8") as fh:
        for m in matches:
            fh.write(json.dumps({
                "match_id": m.get("match_id"),
                "league_id": m.get("league_id"),
                "camp1": (m.get("camp1") or {}).get("team_name"),
                "camp2": (m.get("camp2") or {}).get("team_name"),
                "start_time": m.get("start_time"),
                "battle_ids": [b.get("battle_id")
                               for b in (m.get("match_battle_video_list") or [])],
                "video_urls": extract_video_urls({"results": [m]}),
            }, ensure_ascii=False) + "\n")
    print(f"大场索引: {index_path} ({len(matches)} 场)")

    saved = 0
    for battle in client.iter_battles():
        battle_id = battle.get("battle_id")
        if not battle_id:
            continue
        out = Paths.BATTLES / f"{battle_id}.json"
        if out.exists():
            saved += 1
            continue
        out.write_text(json.dumps(battle, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        saved += 1
        print(f"[{saved}] {battle_id} -> {out.name}")
        if args.limit and saved >= args.limit:
            break

    if client.errors:
        err_log = Paths.RAW / "collect_errors.log"
        err_log.write_text("\n".join(client.errors), encoding="utf-8")
        print(f"{len(client.errors)} 局失败, 见 {err_log}", file=sys.stderr)
    print(f"完成, 共 {saved} 局")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
