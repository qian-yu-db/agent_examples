import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_server.skills.loader import SkillLoader

SAMPLE_SKILL = """---
name: test-skill
description: A test skill
keywords: [revenue, profit, earnings]
---

## Test Skill Guide

Do something useful with financial data.
"""

SAMPLE_SKILL_2 = """---
name: web-skill
description: Web research skill
keywords: [news, recent, market]
---

## Web Research

Search the web for recent news.
"""


@pytest.fixture
def skills_dir(tmp_path):
    d = tmp_path / "skills"
    d.mkdir()
    (d / "finance.md").write_text(SAMPLE_SKILL)
    (d / "web.md").write_text(SAMPLE_SKILL_2)
    return d


def test_load_skills(skills_dir):
    loader = SkillLoader(str(skills_dir))
    assert len(loader._cache) == 2
    names = {s["name"] for s in loader._cache}
    assert "test-skill" in names
    assert "web-skill" in names


def test_get_relevant_skills(skills_dir):
    loader = SkillLoader(str(skills_dir))
    conversation = [{"role": "user", "content": "Show me the revenue and profit for Apple"}]
    results = loader.get_relevant_skills(conversation)
    assert len(results) == 1
    assert "Test Skill Guide" in results[0]


def test_max_skills_limit(skills_dir):
    loader = SkillLoader(str(skills_dir), max_skills=1)
    conversation = [
        {"role": "user", "content": "revenue profit earnings news recent market"}
    ]
    results = loader.get_relevant_skills(conversation)
    assert len(results) == 1


def test_no_match_returns_empty(skills_dir):
    loader = SkillLoader(str(skills_dir))
    conversation = [{"role": "user", "content": "completely unrelated topic xyz"}]
    results = loader.get_relevant_skills(conversation)
    assert len(results) == 0


def test_empty_skills_directory(tmp_path):
    empty_dir = tmp_path / "empty_skills"
    empty_dir.mkdir()
    loader = SkillLoader(str(empty_dir))
    assert len(loader._cache) == 0
    results = loader.get_relevant_skills([{"role": "user", "content": "anything"}])
    assert len(results) == 0
