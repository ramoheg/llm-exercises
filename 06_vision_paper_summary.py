import base64
from pathlib import Path
from typing import Literal

from anthropic import Anthropic
from anthropic.types import ImageBlockParam, Message, MessageParam
from dotenv import load_dotenv

type ImageMediaType = Literal["image/jpeg", "image/png", "image/gif", "image/webp"]

MEDIA_TYPES: dict[str, ImageMediaType] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def get_text(response: Message) -> str:
    return "".join(block.text for block in response.content if block.type == "text")


def create_image_block(image_path: Path) -> ImageBlockParam:
    media_type = MEDIA_TYPES.get(image_path.suffix.lower())

    if media_type is None:
        raise ValueError(f"Unsupported image format: {image_path.suffix}")

    image_data: str = base64.b64encode(image_path.read_bytes()).decode("utf-8")

    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": image_data},
    }


def transcribe_single_page(client: Anthropic, page_path: Path) -> str:
    messages: list[MessageParam] = [
        {
            "role": "user",
            "content": [
                create_image_block(page_path),
                {
                    "type": "text",
                    "text": (
                        "Transcribe the text from this page of a research paper "
                        "as accurately as possible. Respond only with the "
                        "transcribed text, without any introduction."
                    ),
                },
            ],
        }
    ]

    response = client.messages.create(
        model="claude-haiku-5-5", max_tokens=5000, messages=messages
    )

    return get_text(response)


def transcribe_paper(client: Anthropic, pages: list[Path]) -> str:
    transcriptions: list[str] = []

    for page in pages:
        print(f"Transcribing {page.name}...")
        transcriptions.append(transcribe_single_page(client, page))

    return "\n\n".join(transcriptions)


def summarize_text(client: Anthropic, paper_text: str) -> str:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=5000,
        messages=[
            {
                "role": "user",
                "content": (
                    "This is the transcribed content of a research paper:\n\n"
                    f"<paper>{paper_text}</paper>\n\n"
                    "Please summarize this paper for a non-research audience in at "
                    "least 3 paragraphs. Make sure to explain any abbreviations or "
                    "technical jargon, and use analogies when possible."
                ),
            }
        ],
    )

    return get_text(response)


def main() -> None:
    load_dotenv()
    client: Anthropic = Anthropic()

    pages: list[Path] = sorted(Path("images").glob("page*.png"))

    if not pages:
        raise SystemExit("No pages found in the 'images' folder.")

    paper_text: str = transcribe_paper(client, pages)
    summary: str = summarize_text(client, paper_text)

    print(summary)


if __name__ == "__main__":
    main()
