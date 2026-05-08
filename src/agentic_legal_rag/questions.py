from __future__ import annotations

import json
from pathlib import Path

from .models import ANSWER_TYPES, Question


def load_questions(path: Path) -> list[Question]:
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    questions: list[Question] = []
    for item in raw_items:
        answer_type = str(item["answer_type"]).strip()
        if answer_type not in ANSWER_TYPES:
            raise ValueError(f"Unsupported answer_type: {answer_type}")
        questions.append(
            Question(
                question_id=str(item["id"]).strip(),
                text=str(item["question"]).strip(),
                answer_type=answer_type,
            )
        )
    return questions
