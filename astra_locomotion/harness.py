"""Public entry points for the current object-finding policy."""

import os
from pathlib import Path

from justastra.v02.config import DEFAULT, load

from . import MODEL
from .mission import Mission
from .spatial import configure
from .spatial.episode import make_episode
from .transport import AstraConfig, AstraError


def configuration(*, review="route_final", max_actions=32, wall_seconds=1350):
    if (
        type(max_actions) is not int
        or max_actions <= 0
        or type(wall_seconds) is not int
        or wall_seconds <= 0
    ):
        raise ValueError("Use positive integer budgets")
    cfg = load(DEFAULT, "C", False)
    cfg["per_skill_limits"] = True
    configure(cfg, 131, finish_review=review)
    cfg.update(max_actions=max_actions, wall_seconds=wall_seconds, forward_side_margin_m=0.08)
    return cfg


def live_api():
    source = os.environ.get("ASTRA_API_ENV")
    path = Path(source).expanduser() if source else None
    if path is not None and not path.is_file():
        raise AstraError("ASTRA_API_ENV must point to a readable settings file")
    api = AstraConfig.load(path)
    if api.model != MODEL:
        raise AstraError(f"Set ASTRA_MODEL to {MODEL}. This policy rejects fallback models.")
    return api


def build(api, io, evaluator, instruction, cfg):
    if api.model != MODEL:
        raise ValueError("Unexpected model")
    folder = Path(__file__).parent
    prompt = (folder / "action.txt").read_text() + "\n" + (folder / "bounds.txt").read_text()
    mission = Mission("object", instruction, ())
    return make_episode(api, io, evaluator, mission, cfg, prompt)
