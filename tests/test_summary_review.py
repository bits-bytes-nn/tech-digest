"""The checklist review of a finished summary.

What the review corrects is the model's judgment and is not asserted. What is
pinned: a review that reads as a rewrite is discarded, and no failure of it can
lose the card or the draft."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.application.llm_batching import HTMLTagOutputParser
from app.application.prompts.prompts import SummaryReviewPrompt
from app.application.summarize import Summarizer, SummarizerSettings
from app.domain.constants import Language, LanguageModelId
from app.domain.post import Post
from app.domain.summary import SummaryOutput, review_overreach

SENTENCE = "측정값과 메커니즘을 설명하는 문장입니다. "
CODE = "<pre><code>client.invoke(x)</code></pre>"


def _draft(sentences: int = 160, extra: str = "", sections: int = 3) -> str:
    body = "".join(
        f"<h3>섹션 {i}</h3><p>{SENTENCE * (sentences // sections)}</p>"
        for i in range(sections)
    )
    return body + CODE + extra


def _length(html: str) -> int:
    return len(html)


class TestReviewOverreach:
    def test_deleting_sentences_is_a_correction(self):
        before = _draft()
        after = before.replace(SENTENCE * 10, "", 1)
        assert review_overreach(before, after, _length, (0.6, 1.05)) is None

    def test_deleting_a_section_is_a_correction(self):
        assert (
            review_overreach(_draft(), _draft(sections=2), _length, (0.6, 1.05)) is None
        )

    @pytest.mark.parametrize(
        ("after", "reason"),
        [
            (_draft().replace(CODE, ""), "<pre>"),
            (_draft(sections=4), "new or renamed"),
            (_draft().replace("섹션 1", "다른 이름"), "new or renamed"),
            (_draft(sentences=40), "length"),
            (_draft(sentences=200), "length"),
        ],
    )
    def test_a_rewrite_is_caught(self, after, reason):
        assert reason in (review_overreach(_draft(), after, _length, (0.6, 1.05)) or "")

    TABLE = "<table><tr><td>$7</td></tr></table>"

    def _five(self, results: str = "", future: str = "<p>계획입니다.</p>") -> str:
        body = f"<p>{SENTENCE * 40}</p>"
        return (
            f"<h3>📌</h3>{body}<h3>🔄</h3>{body}<h3>🛠️</h3>{body}{CODE}"
            + (f"<h3>📊</h3>{results}" if results else "")
            + (f"<h3>🔮</h3>{future}" if future else "")
        )

    def test_the_checklist_may_empty_both_results_and_future(self):
        # Items for an unmeasured 📊 (a price table) and a 🔮 without plans.
        before = self._five(results=self.TABLE)
        after = self._five(future="")
        assert review_overreach(before, after, _length, (0.6, 1.05)) is None

    def test_a_table_moved_out_of_a_deleted_section_is_kept(self):
        before = self._five(results=self.TABLE)
        after = self._five(future="").replace(CODE, CODE + self.TABLE)
        assert review_overreach(before, after, _length, (0.6, 1.05)) is None

    def test_a_table_lost_from_a_kept_section_is_a_rewrite(self):
        before = self._five().replace(CODE, CODE + self.TABLE)
        assert "<table>" in review_overreach(before, self._five(), _length, (0.6, 1.05))

    def test_three_sections_deleted_is_a_rewrite(self):
        before = self._five(results=self.TABLE)
        after = before.split("<h3>🛠️</h3>")[0]
        assert "deleted" in (
            review_overreach(before, after, _length, (0.0, 1.05)) or ""
        )


class TestReviewStep:
    @staticmethod
    def _summarizer(answer) -> Summarizer:
        s = Summarizer.__new__(Summarizer)
        s.settings = SummarizerSettings(
            filtering_model_id=LanguageModelId.GPT_6_1_SOL,
            summarization_model_id=LanguageModelId.CLAUDE_V5_5_SONNET,
        )
        s.language = Language.KO
        s.image_probe = lambda url: 0

        def reply(_prompt):
            if isinstance(answer, Exception):
                raise answer
            return AIMessage(content=f"<summary>{answer}</summary>")

        s.reviewer = (
            SummaryReviewPrompt.for_language(Language.KO).get_prompt()
            | RunnableLambda(reply)
            | HTMLTagOutputParser(tag_names=["summary"], required_tags=["summary"])
        )
        return s

    @staticmethod
    def _run(s: Summarizer) -> str:
        post = Post(
            title="t",
            link="https://example.com/t",
            published_date=datetime(2026, 12, 12, tzinfo=UTC),
            content="<p>원문 {중괄호} 본문</p>",
        )
        output = SummaryOutput.model_validate({"summary": _draft()})
        _, finalized = s._review(
            post, output, s._finalize_summary(post, output.summary)
        )
        return finalized

    def test_a_correction_replaces_the_draft(self):
        corrected = _draft().replace(SENTENCE * 10, "고친 문장입니다. ", 1)
        assert "고친 문장" in self._run(self._summarizer(corrected))

    @pytest.mark.parametrize(
        "answer",
        [RuntimeError("throttled"), _draft().replace(CODE, ""), "<p>짧음</p>"],
    )
    def test_a_failure_or_a_rewrite_keeps_the_draft(self, answer):
        assert CODE in self._run(self._summarizer(answer))

    def test_no_reviewer_means_no_review(self):
        s = self._summarizer("unused")
        s.reviewer = None
        assert CODE in self._run(s)


@pytest.mark.parametrize("language", list(Language))
def test_the_real_review_prompt_formats(language):
    messages = (
        SummaryReviewPrompt.for_language(language)
        .get_prompt()
        .format_messages(summary="<p>{draft}</p>", post="{source}")
    )
    text = messages[-1].content
    assert "{draft}" in text and "{source}" in text and "<summary>" in text
    # The review sees no one_liner and checks no image URL: those items are the
    # writer's, and the list is renumbered without them.
    assert "one_liner" not in text and "src" not in text
    assert "\n8. " in text and "\n9. " not in text
