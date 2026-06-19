from __future__ import annotations

import json
import statistics
from typing import Any


EXTRACTION_PROMPT = """你是一个记忆编码专家。分析以下文本，提取关键事实，并为每个事实的重要性打分(0-1)。

评分标准:
- 情感强度 (0.4): 用户表达强烈情绪、反复强调、使用感叹或警示性词语。
- 重复频率 (0.3): 若同一事实在近期记忆中出现多次，分高（此上下文暂由系统补充）。
- 认知深度 (0.2): 分析、质疑、对比、总结等深层思考。
- 社会联结 (0.1): 涉及承诺、私人关系、角色责任。

请以JSON格式返回:
{{"facts": [{{"content": "...", "entities": [{{"name": "...", "type": "..."}}], "relations": [{{"source": "...", "target": "...", "relation": "..."}}], "importance": 0.8}}]}}

文本: {text}"""


class LLMAdapter:
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = ""):
        self.model = model
        self.api_key = api_key

    async def _call_llm(self, prompt: str) -> dict[str, Any]:
        import litellm

        response = await litellm.acompletion(
            model=self.model,
            api_key=self.api_key,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)

    async def extract_and_score(self, text: str, samples: int = 3) -> dict[str, Any]:
        prompt = EXTRACTION_PROMPT.format(text=text)
        results = []
        full_result: dict[str, Any] = {"facts": []}
        for _ in range(samples):
            result = await self._call_llm(prompt)
            facts = result.get("facts", [])
            full_result = result
            if facts:
                results.append(facts[0].get("importance", 0.5))

        if not results:
            return {"facts": [], "importance": 0.5, "importance_std": 0.0}

        median_importance = statistics.median(results)
        std_importance = statistics.stdev(results) if len(results) > 1 else 0.0

        return {
            **full_result,
            "importance": median_importance,
            "importance_std": std_importance,
        }
