
import json
import re
from typing import Any

from groq import Groq
from json_repair import loads as repair_json

from .config import GROQ_API_KEY, GROQ_MODEL


class LLMClient:
    def __init__(self):
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Add it to your .env file."
            )

        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = GROQ_MODEL

    def complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0
    ) -> str:

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
            )

            return response.choices[0].message.content or ""

        except Exception as exc:
            raise RuntimeError(
                f"Groq API request failed: {exc}"
            ) from exc

    @staticmethod
    def parse_json(text: str) -> Any:
        """
        Parse JSON returned by the LLM.

        Handles:
        1. Normal JSON responses.
        2. Markdown JSON code blocks.
        3. Extra explanatory text around JSON.
        4. Common malformed JSON responses using json-repair.
        """

        if not text or not text.strip():
            raise ValueError("The model returned an empty response.")

        cleaned = text.strip()

        # Remove Markdown code fences.
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.I
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned
        ).strip()

        # First attempt: standard JSON parsing.
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Find a JSON array or object in the response.
        match = re.search(
            r"\[.*\]|\{.*\}",
            cleaned,
            flags=re.S
        )

        candidate = match.group(0) if match else cleaned

        # Second attempt: parse the extracted JSON.
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

        # Third attempt: repair malformed JSON.
        try:
            repaired = repair_json(candidate)

            if isinstance(repaired, (dict, list)):
                return repaired

        except Exception:
            pass

        raise ValueError(
            "The model did not return valid JSON. "
            f"Response preview: {cleaned[:500]}"
        )

    def extract_triplets(self, text: str) -> list:
        """
        Extract subject-relation-object triplets
        from uploaded document text.
        """

        system = (
            "You extract factual entity relationships. "
            "Return valid JSON only. "
            "Do not include Markdown or explanations."
        )

        user = f"""
Extract factual subject-relation-object triplets from the text.

Return a JSON array.

Each item must contain these string fields:
- subject
- relation
- object

Use concise entity names.
Use uppercase snake_case for relations.
Do not infer facts.
Do not add relationships that are not explicitly supported.

If there are no clear relationships, return [].

TEXT:
{text}
"""

        data = self.parse_json(
            self.complete(system, user)
        )

        if not isinstance(data, list):
            raise ValueError(
                "Triplet extraction response must be a JSON array."
            )

        output = []

        for item in data:
            if not isinstance(item, dict):
                continue

            subject = str(
                item.get("subject", "")
            ).strip()

            relation = str(
                item.get("relation", "")
            ).strip().upper().replace(" ", "_")

            obj = str(
                item.get("object", "")
            ).strip()

            if subject and relation and obj:
                output.append({
                    "subject": subject,
                    "relation": relation,
                    "object": obj
                })

        return output

    def generate_answer(
        self,
        question: str,
        context: str,
        correction_feedback: str = ""
    ) -> str:
        """
        Generate an evidence-grounded answer.
        """

        system = (
            "You are an evidence-grounded assistant. "
            "Answer only using the supplied context. "
            "Do not invent facts, numbers, dates or relationships. "
            "If evidence is insufficient, clearly say so. "
            "Mention document names and page numbers where available."
        )

        user = (
            f"QUESTION:\n{question}\n\n"
            f"EVIDENCE:\n{context}\n\n"
        )

        if correction_feedback:
            user += (
                f"CORRECTION FEEDBACK:\n{correction_feedback}\n\n"
                "Rewrite the answer using only supported claims."
            )
        else:
            user += (
                "Provide a concise answer with evidence references."
            )

        return self.complete(
            system,
            user,
            temperature=0.0
        )

    def verify_claims(
        self,
        claims: list,
        context: str
    ) -> list:
        """
        Verify each generated claim against retrieved evidence.

        Unsupported or missing verification results are
        treated as unsupported.
        """

        if not claims:
            return []

        system = (
            "You are a strict evidence verifier. "
            "Return only a valid JSON array. "
            "Do not include Markdown or explanations outside JSON."
        )

        user = f"""
For each claim, decide whether the evidence directly supports it.

Return a JSON array in the same order as the claims.

Each object must contain:
- claim: string
- supported: boolean
- reason: short string

Rules:
1. Mark supported only when evidence directly supports the claim.
2. Do not rely on assumptions or outside knowledge.
3. If evidence is insufficient, mark supported as false.
4. Return exactly one object for each input claim.

CLAIMS:
{json.dumps(claims, ensure_ascii=False)}

EVIDENCE:
{context}
"""

        data = self.parse_json(
            self.complete(system, user, temperature=0.0)
        )

        if not isinstance(data, list):
            raise ValueError(
                "Claim verification response must be a JSON array."
            )

        results = []

        for index, claim in enumerate(claims):

            item = (
                data[index]
                if index < len(data) and isinstance(data[index], dict)
                else {}
            )

            supported_value = item.get("supported", False)

            # Accept only an actual boolean.
            if not isinstance(supported_value, bool):
                supported_value = False

            results.append({
                "claim": claim,
                "supported": supported_value,
                "reason": str(
                    item.get(
                        "reason",
                        "No valid verification result returned."
                    )
                )
            })

        return results
