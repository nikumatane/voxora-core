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
    hints = glossary.hints(text) if glossary else ""
    terms = f"术语：{hints}" if hints else ""
    if terms:
        previous = f"{previous}\n{terms}".lstrip()
    separators = metadata = ()
    pending = ()
    if previous:
        heading = "〖背景信息〗"
        request = f"请结合背景信息{instruction}。"
        body = "〖待翻译文本〗"
        prompt = f"{heading}\n{previous}\n{request}\n{body}\n{text}"
        # Hy-MT sometimes translates the context, then repeats the request
        # inline. Match the active language pair, never a quoted source marker.
        inline = (
            f"结合背景信息{comma}{instruction}{colon}"
            for comma in ("，", ",", "")
            for colon in ("：", ":")
        )
        separators = tuple(m for m in (request, body, *inline) if m not in text)
        metadata = tuple(m for m in (heading, terms, hints) if m and m not in text)
        if on_update is not None:
            # An echo can start mid-line and span several generated tokens.
            markers = separators + metadata
            pending = tuple({m[:i] for m in markers for i in range(1, len(m))})
    else:
        prompt = f"{instruction}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"

    def caption(raw: str) -> str:
        for marker in separators:
            raw = raw.rpartition(marker)[2]
        # The glossary can be copied after the translation as well as before it.
        for field in metadata:
            raw = raw.replace(field, "")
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
                    if visible and not visible.endswith(pending):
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
