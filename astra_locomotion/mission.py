"""Task state contains explicit user instructions only. Simulation labels stay in scoring."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Arrival:
    status: str
    evidence: str

    @classmethod
    def parse(cls, value):
        if (
            not isinstance(value, dict)
            or set(value) != {"status", "evidence"}
            or value["status"] not in ("reached", "not_reached", "uncertain")
            or not isinstance(value["evidence"], str)
            or not value["evidence"].strip()
        ):
            raise ValueError("Expected a checkpoint verdict with visible evidence")
        return cls(**value)


@dataclass
class Mission:
    mode: str
    instruction: str
    checkpoints: tuple
    accepted: list = field(default_factory=list)

    def __post_init__(self):
        if self.mode not in ("course", "object") or not self.instruction.strip():
            raise ValueError("Supply a mode and original task")
        if self.mode == "course" and not self.checkpoints:
            raise ValueError("Course requires a destination")
        if any(not t.strip() for t in self.checkpoints):
            raise ValueError("Empty checkpoint")

    @property
    def on_route(self):
        return len(self.accepted) < len(self.checkpoints)

    @property
    def goal(self):
        return self.checkpoints[len(self.accepted)] if self.on_route else self.instruction

    def context(self):
        return dict(
            original_instruction=self.instruction,
            active_phase="COURSE" if self.on_route else "OBJECT",
            active_goal=self.goal,
            checkpoints=self.checkpoints,
            confirmed_checkpoints=list(self.accepted),
            task_mode=self.mode,
        )

    def accept_course(self, verdict, frame):
        if not self.on_route or verdict.status != "reached":
            raise ValueError("No confirmed checkpoint")
        self.accepted.append(dict(checkpoint=self.goal, frame=frame, evidence=verdict.evidence))
        return not self.on_route and self.mode == "course"
