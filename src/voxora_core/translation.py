"""Supported subtitle languages and local text translation, independent of ASR."""

from collections.abc import Callable

from .dimensions import screen_dimensions
from .glossary import Glossary

# Keys are Whisper codes. Values double as display names and Hy-MT3 prompt names.
LANGUAGES = {"zh": "简体中文", "en": "英语", "ja": "日语", "ko": "韩语"}


def target_name(code: str) -> str:
    if code not in LANGUAGES:
        raise ValueError(f"unsupported translation target: {code}")
    return LANGUAGES[code]


def translate_text(
    mt,
    text: str,
    *,
    source: str | None = "auto",
    target: str = "zh",
    previous: str = "",
    glossary: Glossary | None = None,
    on_update: Callable[[str], None] | None = None,
) -> str:
    """Translate a single cue with an existing chat model and optional source context.

    Pass the source code to skip same-language inference. For an unknown source
    or a Whisper-only code, the model infers the language from the text.
    Updates replace the current cue. Only the return value is final.
    """
    destination = target_name(target)
    if source == target:
        if on_update is not None:
            on_update(text)
        return text

    if source == "en":
        text = screen_dimensions(text)

    # Preserve the existing Chinese-target prompt, including its context markers.
    origin = LANGUAGES.get(source, "") if source and target != "zh" else ""
    instruction = f"将以下{origin}文本翻译为{destination}"
    heading = "〖背景信息〗"
    separator = f"请结合背景信息{instruction}。\n〖待翻译文本〗"
    if glossary and (hints := glossary.hints(text)):
        previous = f"{previous}\n术语：{hints}".lstrip()
    if previous:
        prompt = f"{heading}\n{previous}\n{separator}\n{text}"
    else:
        prompt = f"{instruction}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
    # Hy-MT can echo the context header or return both the translated context
    # and the requested line. Never remove a marker quoted in the input itself.
    clean_echo = previous and heading not in text and separator not in text

    def caption(raw: str) -> str:
        if clean_echo:
            raw = raw.rpartition(separator)[2].lstrip().removeprefix(heading)
        return raw.strip()

    response = mt.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.0,
        repeat_penalty=1.05,
        **({"stream": True} if on_update is not None else {}),
    )
    if on_update is None:
        choice = response["choices"][0]
        finish = choice["finish_reason"]
        result = choice["message"]["content"]
    else:
        finish = None
        result = ""
        for chunk in response:
            choice = chunk["choices"][0]
            piece = choice["delta"].get("content")
            if piece:
                result += piece
                if piece.strip():
                    visible = caption(result)
                    # A separator can span several generated tokens.
                    line = visible.rsplit("\n", 1)[-1]
                    if visible and not (
                        clean_echo
                        and (
                            separator.startswith(line)
                            or separator.split("\n")[0] in visible
                            or heading.startswith(line)
                        )
                    ):
                        on_update(visible)
            finish = choice["finish_reason"]
            if finish is not None:
                break
        if finish is None:
            raise RuntimeError("translation stream ended without a finish reason")
    if finish == "length":
        raise RuntimeError("translation hit the token limit")
    result = caption(result or "")
    if not result:
        raise RuntimeError("translator returned empty text")
    return result
