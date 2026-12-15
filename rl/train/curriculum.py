"""Online curriculum. Replay selects question IDs for fresh on-policy rollouts."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class CurriculumConfig:
    replay_ratio: float = 0.10
    cooldown: int = 30
    max_cooldown: int = 200
    easy_patience: int = 2
    easy_cooldown: int = 100

    def __post_init__(self):
        if not 0 <= self.replay_ratio <= 1:
            raise ValueError("--replay-ratio 必须在 [0, 1] 内")
        if not 1 <= self.cooldown <= self.max_cooldown:
            raise ValueError("冷却间隔必须满足 1 ≤ replay-cooldown ≤ replay-max-cooldown")
        if min(self.easy_patience, self.easy_cooldown) < 1:
            raise ValueError("简单题连续次数和复查间隔必须为正")


@dataclass
class QuestionStats:
    pool: str = "active"
    due: int = 0
    last_draw: int = 0
    delay: int = 0
    easy_streak: int = 0
    pass_rate: float | None = None


class CurriculumPool:
    """Schedule cooldowns in optimizer updates, quotas in question slots."""

    def __init__(self, task_ids: list[str], config: CurriculumConfig | None = None):
        self.config = config or CurriculumConfig()
        self._stats = {task_id: QuestionStats() for task_id in task_ids}
        self.updates = 0
        self._round = 0
        self._easy_slots = 0
        self._credit = Fraction(0)
        self._ratio = Fraction(str(self.config.replay_ratio))
        self.forced_probe = False

    def __len__(self) -> int:
        return len(self._stats)

    def status(self, task_id: str) -> str:
        return self._stats[task_id].pool

    def active_ids(self) -> list[str]:
        return [key for key, s in self._stats.items() if s.pool == "active"]

    def retired_ids(self) -> list[str]:
        return [key for key, s in self._stats.items() if s.pool != "active"]

    def observe_group(self, task_id: str, outcomes: list[bool], *,
                      expected: int, has_signal: bool | None) -> None:
        """Use verifier correctness for difficulty and actual keep flags for signal.

        Unknown signal means packing lost samples. A partial group can prove
        success on a hard question, but never proves all-wrong or mastery.
        """
        s = self._stats[task_id]
        cfg = self.config
        if len(outcomes) != expected or not outcomes:
            s.easy_streak = 0
            if s.pool == "hard" and any(outcomes):
                s.pool, s.delay = "active", 0
            elif s.pool == "easy" and (False in outcomes or has_signal is True):
                s.pool = "active"
            elif s.pool != "active":
                # Requeue behind other due questions after a failed request.
                s.due = max(self.updates, s.due)
            return

        s.pass_rate = sum(outcomes) / len(outcomes)
        if not any(outcomes):
            s.pool = "hard"
            s.easy_streak = 0
            s.delay = min(cfg.max_cooldown, 2 * s.delay) if s.delay else cfg.cooldown
            s.due = self.updates + s.delay
            return

        s.delay = 0
        if s.pool == "hard" or not all(outcomes) or has_signal is True:
            s.pool, s.easy_streak = "active", 0
        elif has_signal is False:
            s.easy_streak += 1
            if s.easy_streak >= cfg.easy_patience:
                s.pool = "easy"
                s.due = self.updates + cfg.easy_cooldown
        else:
            s.easy_streak = 0
            if s.pool == "easy":
                s.due = max(self.updates, s.due)

    def sample(self, n: int, rng) -> list[str]:
        """Prefer overdue hard questions. Recheck at most one due easy question.

        Carry fractional slots (4 questions at 10% earns 4 slots per 10 rounds).
        Unused whole slots go to active questions, never a catch-up burst.
        """
        if n < 1:
            raise ValueError("每轮至少抽取一道题")
        self._round += 1
        self.forced_probe = False
        n = min(n, len(self))
        active = self.active_ids()
        waiting = [key for key in self.retired_ids()
                   if self._ratio or self.status(key) == "easy"]
        due = [key for key in waiting if self._stats[key].due <= self.updates]
        due.sort(key=lambda key: (self._stats[key].due, self._stats[key].last_draw))
        hard = [key for key in due if self.status(key) == "hard"]
        easy = [key for key in due if self.status(key) == "easy"]

        quota, self._credit = divmod(self._credit + n * self._ratio, 1)
        chosen = hard[:quota]
        # Reserve one easy probe per 100 slots, carrying a collision with
        # a hard replay into the next round with room.
        self._easy_slots += n
        if self._easy_slots >= 100:
            if not easy:
                self._easy_slots %= 100
            elif len(chosen) < n:
                chosen.append(easy[0])
                self._easy_slots -= 100
            else:
                self._easy_slots = 100
        chosen.extend(rng.sample(active, min(len(active), n - len(chosen))))
        # With too few active questions, fill from already eligible IDs only.
        if len(chosen) < n:
            taken = set(chosen)
            chosen.extend([key for key in due if key not in taken][:n - len(chosen)])
        if not chosen and waiting:
            # With no updates the clock cannot advance. Probe just one ID,
            # rotating through the least recently tried questions.
            self.forced_probe = True
            chosen = [min(waiting, key=lambda key: (self._stats[key].last_draw,
                                                     self._stats[key].due))]
        for key in chosen:
            self._stats[key].last_draw = self._round
        rng.shuffle(chosen)
        return chosen

    def summary(self) -> dict:
        judged = [s.pass_rate for s in self._stats.values() if s.pass_rate is not None]
        hard = [s for s in self._stats.values() if s.pool == "hard"]
        easy = sum(s.pool == "easy" for s in self._stats.values())
        return {
            "pool": len(self),
            "active": len(self) - len(hard) - easy,
            "retired": len(hard) + easy,
            "judged": len(judged),
            "too_easy": easy,
            "too_hard": len(hard),
            "hard_due": sum(s.due <= self.updates for s in hard),
            "updates": self.updates,
            "mean_pass_rate": round(sum(judged) / len(judged), 4) if judged else 0.0,
        }
