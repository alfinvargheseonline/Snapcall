from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional, Union

# A rule function returns an option label, or None when it does not apply.
RuleFn = Callable[[str, dict[str, str], str], Optional[str]]


@dataclass(frozen=True)
class Rule:
    """Answer `answer` when `pattern` is found in the evidence.

    `question` limits the rule to one exact question; leave it as None to apply
    the rule to every question that offers `answer` as an option.
    """

    answer: str
    pattern: str
    question: str | None = None
    ignore_case: bool = True

    def __call__(self, question: str, options: dict[str, str], evidence: str) -> str | None:
        if self.question is not None and self.question != question:
            return None
        flags = re.IGNORECASE if self.ignore_case else 0
        if re.search(self.pattern, evidence, flags):
            return self.answer
        return None


AnyRule = Union[Rule, RuleFn]


def first_match(rules: list[AnyRule], question: str, options: dict[str, str], evidence: str) -> str | None:
    """Return the answer of the first rule that applies and names a valid option."""
    for rule in rules:
        answer = rule(question, options, evidence)
        if answer is not None and answer in options:
            return answer
    return None
