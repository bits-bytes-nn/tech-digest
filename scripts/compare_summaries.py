"""Compare two ways of writing summaries on the same real articles, and say which is better.

    python scripts/compare_summaries.py collect                   # freeze articles from sent issues
    python scripts/compare_summaries.py write --label base        # COSTS MONEY: summarize them
    ...edit a prompt, or pass --model...
    python scripts/compare_summaries.py write --label new         # COSTS MONEY
    python scripts/compare_summaries.py judge base new            # COSTS MONEY: verdict

``write`` runs the production writer of the working tree, so a label is whatever the
tree and flags were at the time. ``judge`` asks a model of another vendor than the writer:

- per summary, which statements the source does not support and which key points are
  missing. A finding counts only if its quote really is in the summary (for an error) or
  in the source (for an omission), so the judge cannot invent one;
- per article, which of the two a practitioner should receive, asked twice with the order
  swapped. A preference counts only if both orders agree.

The verdict is a sign test on those preferences. With few articles most differences are
noise and the answer is "no difference". Run the same tree under two labels to see how
much noise there is.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
from bs4 import BeautifulSoup

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.adapters.bedrock import BedrockLanguageModelFactory
from app.application.llm_batching import retry_with_backoff
from app.domain.constants import EnvVars, LanguageModelId
from app.domain.content import visible_text
from app.domain.post import Post

STORE = Path(__file__).resolve().parent.parent / "inputs" / "compare"
JUDGE = LanguageModelId.GPT_6_2_SOL

CHECK_PROMPT = """You check a Korean summary of a technical article against the article.

<article>
{article}
</article>

<summary>
{summary}
</summary>

1. "errors": statements in the summary that the article contradicts or does not support: a wrong
   number, unit, name or attribution, a condition or hedge that was lost, a possibility stated as a
   fact, an invented reason or plan. Translation, rounding marked as such, the definition of a
   widely known term and a paraphrase with the same meaning are not errors.
2. "missing": at most three points without which a practitioner would misjudge the article: its main
   result, how the mechanism works, a limitation or requirement that decides whether they can use it.
   Details the summary could reasonably leave out are not missing.

Quote exactly, character for character: for an error the shortest telling passage of the summary, for
an omission the passage of the article. Empty lists are a normal answer.

Answer with JSON only:
{{"errors": [{{"summary_quote": "...", "article_says": "...", "why": "..."}}],
 "missing": [{{"article_quote": "...", "why": "..."}}]}}"""

PREFER_PROMPT = """Two Korean summaries of the same technical article are candidates for a weekly newsletter.
Its readers are engineers who work with this technology. They read it instead of the article and have
a few minutes.

<article>
{article}
</article>

<summary id="1">
{first}
</summary>

<summary id="2">
{second}
</summary>

Which one serves these readers better? Weigh, in this order: correct; explains what is new and how it
works well enough to act on; says it without repetition or filler; reads as natural Korean. More text
is not better by itself, and neither is less.

Answer with JSON only: {{"better": 1, 2 or 0 if there is no real difference, "why": "one sentence"}}"""


@dataclass(frozen=True)
class Verdict:
    wins_a: int
    wins_b: int
    p_value: float

    @property
    def text(self) -> str:
        if self.p_value >= 0.05:
            return "no difference"
        return "B is better" if self.wins_b > self.wins_a else "B is worse"


def sign_test(wins_a: int, wins_b: int) -> Verdict:
    """Two-sided exact sign test; articles without an agreed preference are left out."""
    n, k = wins_a + wins_b, max(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n if n else 1.0
    return Verdict(wins_a, wins_b, min(1.0, 2 * tail))


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


def confirmed(findings: Any, key: str, text: str) -> list[dict[str, str]]:
    """The findings whose quote under ``key`` occurs in ``text``, ignoring spacing and
    punctuation."""
    haystack = _squash(text)
    return [
        f
        for f in (findings if isinstance(findings, list) else [])
        if isinstance(f, dict)
        and (quote := _squash(str(f.get(key, ""))))
        and quote in haystack
    ]


def agreed_preference(forward: int, swapped: int) -> str | None:
    """ "a" or "b" when the judge picked the same summary in both orders.

    ``forward`` had A first, ``swapped`` had B first.
    """
    if forward == 1 and swapped == 2:
        return "a"
    if forward == 2 and swapped == 1:
        return "b"
    return None


def parse_json(answer: str) -> dict[str, Any]:
    start, end = answer.find("{"), answer.rfind("}")
    parsed = json.loads(answer[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed


def collect(args: argparse.Namespace, config: Any, sessions: Any) -> int:
    """Freeze the source of every article in the last ``--issues`` sent issues."""
    from app.adapters.feeds import _scrape_full_content

    s3 = sessions(config.resources.default_region_name).client("s3")
    bucket, prefix = config.resources.s3_bucket_name, config.resources.s3_prefix
    listing = s3.list_objects_v2(
        Bucket=bucket, Prefix=f"{prefix}/newsletters/newsletter-{args.stage}-"
    )
    keys = sorted(o["Key"] for o in listing.get("Contents", []))[-args.issues :]
    target = STORE / "articles"
    target.mkdir(parents=True, exist_ok=True)
    for key in keys:
        issue = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
        soup = BeautifulSoup(issue, "html.parser")
        date = re.findall(r"\d{4}-\d{2}-\d{2}", key)[-1]
        titles = [h.get_text(strip=True) for h in soup.select("h2.card-title")]
        links = [str(a["href"]) for a in soup.select("a.cta[href]")]
        for title, link in zip(titles, links, strict=True):
            content = _scrape_full_content(link, body_fallback=False)
            if not content:
                print(f"skipped (page not readable): {link}")
                continue
            name = f"{date}-{re.sub(r'[^a-z0-9]+', '-', title.lower())[:60]}.json"
            (target / name).write_text(
                json.dumps(
                    {"title": title, "link": link, "date": date, "content": content},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
    print(f"{len(list(target.glob('*.json')))} articles in {target}")
    return 0


def _articles(limit: int | None) -> dict[str, dict[str, Any]]:
    paths = sorted((STORE / "articles").glob("*.json"), reverse=True)[:limit]
    if not paths:
        raise SystemExit("no articles; run `collect` first")
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in paths}


def write(args: argparse.Namespace, config: Any, sessions: Any) -> int:
    from app.adapters.http import probe_email_image
    from app.application.llm_batching import retry_deadline
    from app.application.write import SummaryWriter
    from app.domain.summary import SummarizationOptions

    articles = _articles(args.limit)
    settings = config.summarization.model_dump()
    if args.model:
        settings["summarization_model_id"] = args.model
    writer = SummaryWriter(
        BedrockLanguageModelFactory(
            boto_session=sessions(config.resources.bedrock_region_name)
        ),
        SummarizationOptions.model_validate(settings),
        probe_email_image,
        give_up_at=retry_deadline(),
    )
    posts = {
        name: Post(
            title=a["title"],
            link=a["link"],
            published_date=a["date"],
            content=a["content"],
            images=Post._extract_images(a["content"], a["link"]),
        )
        for name, a in articles.items()
    }
    writer.write(list(posts.values()))
    target = STORE / args.label
    target.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, post in posts.items():
        if post.summary:
            record = {"one_liner": post.one_liner, "summary": post.summary}
            (target / f"{name}.json").write_text(
                json.dumps(record, ensure_ascii=False), encoding="utf-8"
            )
            written += 1
    print(f"{written} of {len(posts)} summaries in {target}")
    return 0 if written == len(posts) else 1


def judge(args: argparse.Namespace, config: Any, sessions: Any) -> int:
    llm = BedrockLanguageModelFactory(
        boto_session=sessions(config.resources.bedrock_region_name)
    ).get_model(model_id=JUDGE, max_tokens=16000, stage="judge")

    @retry_with_backoff("judge")
    def ask(prompt: str) -> dict[str, Any]:
        return parse_json(llm.invoke(prompt).text)

    def load(label: str, name: str) -> dict[str, str] | None:
        path = STORE / label / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def compare(item: tuple[str, dict[str, Any]]) -> dict[str, Any] | None:
        name, article = item
        pair = {
            side: load(label, name) for side, label in (("a", args.a), ("b", args.b))
        }
        if not (pair["a"] and pair["b"]):
            return None
        source = visible_text(article["content"])
        texts = {
            side: f"{s['one_liner']}\n\n{visible_text(s['summary'])}"
            for side, s in pair.items()
            if s
        }
        row: dict[str, Any] = {"name": name, "source_chars": len(source)}
        for side, text in texts.items():
            found = ask(CHECK_PROMPT.format(article=source, summary=text))
            row[side] = {
                "chars": len(text),
                "errors": confirmed(found.get("errors"), "summary_quote", text),
                "missing": confirmed(found.get("missing"), "article_quote", source),
            }
        orders = [
            ask(PREFER_PROMPT.format(article=source, first=texts[x], second=texts[y]))
            for x, y in (("a", "b"), ("b", "a"))
        ]
        row["preferred"] = agreed_preference(*(int(o.get("better", 0)) for o in orders))
        row["why"] = [o.get("why", "") for o in orders]
        return row

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = [r for r in pool.map(compare, _articles(args.limit).items()) if r]
    if not rows:
        raise SystemExit("the two labels share no article")
    print(f"{'article':52} {'chars a/b':>13} {'errors':>7} {'missing':>8}  prefers")
    for r in rows:
        a, b = r["a"], r["b"]
        print(
            f"{r['name'][:52]:52} {a['chars']:>6}/{b['chars']:<6} "
            f"{len(a['errors']):>3}/{len(b['errors']):<3} "
            f"{len(a['missing']):>3}/{len(b['missing']):<3}   {r['preferred'] or '-'}"
        )
    for label, side in ((args.a, "a"), (args.b, "b")):
        print(
            f"\n{side.upper()} = {label}: mean {sum(r[side]['chars'] for r in rows) / len(rows):.0f} "
            f"chars, {sum(len(r[side]['errors']) for r in rows)} errors, "
            f"{sum(len(r[side]['missing']) for r in rows)} missing points"
        )
    wins = [r["preferred"] for r in rows]
    verdict = sign_test(wins.count("a"), wins.count("b"))
    print(
        f"\nPreferred in both orders: A {verdict.wins_a}, B {verdict.wins_b}, "
        f"undecided {wins.count(None)} (p = {verdict.p_value:.3f}): {verdict.text}"
    )
    report = STORE / f"{args.a}-vs-{args.b}.json"
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"details: {report}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--stage", default="prod", help="stage config and archive to use"
    )
    parser.add_argument(
        "--profile", default=None, help="AWS profile; '' uses ambient credentials"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="newest N articles only"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--issues", type=int, default=8)
    p.set_defaults(run=collect)
    p = sub.add_parser("write")
    p.add_argument("--label", required=True)
    p.add_argument("--model", default=None, help="summarization model id override")
    p.set_defaults(run=write)
    p = sub.add_parser("judge")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--concurrency", type=int, default=4)
    p.set_defaults(run=judge)
    args = parser.parse_args()
    os.environ[EnvVars.CONFIG_FILE_SUFFIX.value] = args.stage

    from app.configs import Config

    config = Config.load()

    profile = config.resources.profile_name if args.profile is None else args.profile

    def sessions(region: str) -> boto3.Session:
        return boto3.Session(region_name=region, profile_name=profile or None)

    return args.run(args, config, sessions)


if __name__ == "__main__":
    sys.exit(main())
