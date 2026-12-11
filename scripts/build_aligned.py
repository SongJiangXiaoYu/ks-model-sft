"""把 battle JSON 与帧序列对齐成训练样本。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.align import align_battle
from hok.config import Paths, ensure_dirs


def build_battle_level_samples(battle: dict, battle_id: str) -> list:
    """每局额外产出 B(整局复盘) / C(BP决策) / A(英雄知识) 三类样本。

    只有 D(逐帧战术指令) 来自抽帧; B/C/A 是局级样本, 与帧无关。
    四类都必须产出, 否则数据集里只有 D 一类, 其余能力无从训练。
    """
    out = []
    camp1 = battle.get("camp1") or {}
    camp2 = battle.get("camp2") or {}
    players = battle.get("battle_player_list") or []

    # B: 整局复盘
    out.append({
        "sample_id": f"{battle_id}__B",
        "battle_id": battle_id,
        "capability": "B",
        "state": {
            "battle_id": battle_id,
            "game_duration": battle.get("game_duration"),
            "camp1": camp1,
            "camp2": camp2,
            "players": players,
        },
    })

    # C: BP 决策 (bp_list 每项含 camp / is_ban_or_pick(0=禁用 1=选择) / hero_name / position)
    out.append({
        "sample_id": f"{battle_id}__C",
        "battle_id": battle_id,
        "capability": "C",
        "state": {"bp_list": battle.get("bp_list") or []},
    })

    # A: 英雄知识 (每个出场英雄一条)
    for p in players:
        hero = p.get("hero_name")
        if not hero:
            continue
        sa = p.get("SummonerAbilityInfo") or {}
        out.append({
            "sample_id": f"{battle_id}__A__{hero}",
            "battle_id": battle_id,
            "capability": "A",
            "state": {
                "hero_name": hero,
                "position_desc": p.get("position_desc"),
                "summoner_ability": sa.get("summoner_ability_name"),
                "summoner_ability_desc": sa.get("summoner_ability_desc"),
                "skills": p.get("BriefHeroSkillList") or [],
                "equip_list": p.get("BriefEquipList") or [],
                "performance": {
                    "kill_num": p.get("kill_num"),
                    "death_num": p.get("death_num"),
                    "assist_num": p.get("assist_num"),
                    "gold": p.get("gold"),
                    "hurt_total": p.get("hurt_total"),
                    "mvp_score": p.get("mvp_score"),
                    "participation_rate": p.get("participation_rate"),
                },
            },
        })
    return out


def main() -> int:
    ensure_dirs()
    n = 0
    for battle_file in sorted(Paths.BATTLES.glob("*.json")):
        battle = json.loads(battle_file.read_text(encoding="utf-8"))
        battle_id = battle.get("battle_id") or battle_file.stem
        frame_dir = Paths.FRAMES / battle_id
        samples = []
        if frame_dir.exists():
            frames = [f.name for f in sorted(frame_dir.glob("f_*.jpg"))]
            if frames:
                # clocks.json 在就是"OCR 跑过了", 哪怕是空的(全没读到)
                # 也必须传进去 —— 空 dict 与 None 语义不同:
                #   None = 从没跑过 OCR -> 允许退回等比映射
                #   {}   = 跑了但一帧没读到 -> 该局不产出样本
                clocks_file = frame_dir / "clocks.json"
                clocks = None
                if clocks_file.exists():
                    clocks = json.loads(clocks_file.read_text(encoding="utf-8"))
                samples = align_battle(battle, frames, clocks)
                for s in samples:
                    s["frame_path"] = str(frame_dir / s["frame"])
                    s["sample_id"] = f"{battle_id}__{s['frame']}"
                    s["battle_id"] = battle_id
                    s["capability"] = "D"
        # B/C/A 是局级样本, 即使这局没有抽到帧也要产出
        samples.extend(build_battle_level_samples(battle, battle_id))
        if not samples:
            continue
        out = Paths.ALIGNED / f"{battle_id}.json"
        out.write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
        n += 1
        if n % 20 == 0:
            print(f"已对齐 {n} 局")
    print(f"完成, 对齐 {n} 局 -> {Paths.ALIGNED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
