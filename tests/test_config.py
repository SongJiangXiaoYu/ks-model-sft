import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok import config


def test_paths_are_under_project_root():
    assert str(config.Paths.ROOT).endswith("hok-model")
    assert config.Paths.DATA.is_relative_to(config.Paths.ROOT)


def test_hok_api_base_points_to_official_host():
    assert config.HOK_API_BASE.startswith("https://hok-prod.comp.smoba.qq.com")
    assert config.HOK_API_BASE.endswith("/leaguesite")


def test_ffmpeg_dir_contains_ffmpeg_exe():
    exe = config.FFMPEG_DIR / "ffmpeg.exe"
    assert exe.exists(), f"KS bundled ffmpeg not found: {exe}"


def test_valid_actions_has_exactly_ten_members():
    assert len(config.VALID_ACTIONS) == 10
    for a in ("推线", "回城", "开龙", "抓人", "撤退", "抱团", "支援", "发育", "补兵", "探草"):
        assert a in config.VALID_ACTIONS


def test_split_ratio_in_range():
    assert 0.0 < config.SPLIT_RATIO < 1.0
