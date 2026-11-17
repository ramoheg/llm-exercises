from dataclasses import dataclass
from pathlib import Path

import wikipedia  # pyright: ignore[reportMissingTypeStubs]

OUTPUT_FILE: Path = Path("output/research_reading.md")


@dataclass
class Article:
    title: str
    url: str


def find_articles(article_titles: list[str]) -> list[Article]:
    articles: list[Article] = []

    for title in article_titles:
        try:
            results: list[str] = wikipedia.search(title)  # pyright: ignore[reportUnknownVariableType]
            page = wikipedia.page(results[0], auto_suggest=False)  # pyright: ignore[reportUnknownMemberType]
            articles.append(Article(title=str(page.title), url=str(page.url)))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
        except (IndexError, wikipedia.DisambiguationError, wikipedia.PageError):
            continue

    return articles


def add_to_research_reading_file(articles: list[Article], topic: str) -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [f"## {topic}", ""]
    lines.extend(f"* [{article.title}]({article.url})" for article in articles)

    with OUTPUT_FILE.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n\n")


def generate_wikipedia_reading_list(
    research_topic: str, article_titles: list[str]
) -> int:
    articles: list[Article] = find_articles(article_titles)
    add_to_research_reading_file(articles, research_topic)
    return len(articles)
