import os

import yaml


class SkillLoader:
    def __init__(self, skills_path: str, max_skills: int = 3):
        self.skills_path = skills_path
        self.max_skills = max_skills
        self._cache: list[dict] = []
        self._load_skills()

    def _load_skills(self):
        if not os.path.isdir(self.skills_path):
            return
        for f in os.listdir(self.skills_path):
            if not f.endswith(".md"):
                continue
            with open(os.path.join(self.skills_path, f)) as fh:
                content = fh.read()
            frontmatter, body = self._parse_frontmatter(content)
            self._cache.append({
                "name": frontmatter.get("name", f),
                "keywords": frontmatter.get("keywords", []),
                "body": body,
            })

    def _parse_frontmatter(self, content: str) -> tuple[dict, str]:
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                return yaml.safe_load(parts[1]) or {}, parts[2].strip()
        return {}, content

    def get_relevant_skills(self, conversation: list[dict]) -> list[str]:
        recent_text = " ".join(
            m.get("content", "")
            for m in conversation[-5:]
            if isinstance(m.get("content"), str)
        ).lower()

        scored = []
        for skill in self._cache:
            score = sum(1 for kw in skill["keywords"] if kw.lower() in recent_text)
            if score > 0:
                scored.append((score, skill))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s["body"] for _, s in scored[: self.max_skills]]
