# Voxora Core

把本地视频、音频文件或 PCM 片段翻译成带时间轴的字幕。首次准备依赖和模型后可断网运行。命令行可单独使用，也为 [Voxora Pot](https://github.com/nikumatane/voxora-pot) 和 [Voxora Live](https://github.com/nikumatane/voxora-live) 提供 Python 接口。

**0.1.0 预览版**已在 Apple Silicon 上用合成的英、日语音频和含有长静音的 MP4 跑通中文翻译。文件模式适用于播放前生成字幕。实时应用和播放器适配在各自仓库维护。

## 快速开始

使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。从源码安装时，llama-cpp-python 可能需要本地 C++ 工具链。macOS 使用 Xcode Command Line Tools，Windows 使用带 C++ 桌面开发组件的 Visual Studio Build Tools。

```sh
git clone https://github.com/nikumatane/voxora-core.git
cd voxora-core
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[inference]'
python tools/fetch_models.py
voxora-core translate movie.mkv --source ja --target zh --bilingual \
  --asr models/whisper-small --mt models/Hy-MT3-1.8B-Q4_K_M.gguf
```

Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活环境，并将最后一条命令写在一行。可使用 `python tools/fetch_models.py --host modelscope` 从 ModelScope 获取同一组文件。首次下载约 1.83 GB，逐个校验 SHA-256。已有文件校验失败时，脚本停止并报告文件名。

输出为 UTF-8 的 `movie.zh.bilingual.srt`。省略 `--bilingual` 只保留译文。用 `-o movie.srt` 指定输出位置。命令拒绝覆盖已有文件。全静音输入可能得到空文件，完成时显示字幕条数。

### Live 与 Pot 共享模型

两端可以共用一份翻译模型，各自保存识别模型的选择。默认选中 Small。安装模型需要显式操作，打开设置、查看列表和运行推理都不会触发下载。

| 组合 | 识别模型 | 共用翻译模型 | 首次安装合计 |
|---|---:|---:|---:|
| [Whisper Base](https://huggingface.co/Systran/faster-whisper-base) | 148 MB | Hy-MT3 1.8B Q4_K_M | 1.50 GB |
| [Whisper Small](https://huggingface.co/Systran/faster-whisper-small) | 486 MB | Hy-MT3 1.8B Q4_K_M | 1.83 GB |
| [Whisper Medium](https://huggingface.co/Systran/faster-whisper-medium) | 1.53 GB | Hy-MT3 1.8B Q4_K_M | 2.88 GB |

表中使用十进制容量。已有翻译模型时，切换组合只需要安装缺少的识别文件。应用可以直接调用 `voxora_core.models`，开发调试也可用以下命令。

```sh
python -m voxora_core.models list --client live
python -m voxora_core.models install --client live --profile base --host huggingface
python -m voxora_core.models select --client live --profile base
python -m voxora_core.models list --client pot
```

想在 Live 使用 Medium 时，把上面两条安装和选择命令中的 `--profile base` 改成 `--profile medium`。已有的 Hy-MT3 文件通过校验后会直接复用。单独使用 Core 时，可运行 `python tools/fetch_models.py --profile medium`，再把翻译命令的识别路径改为 `--asr models/whisper-medium`。

- `list` 只检查文件是否存在、长度是否匹配，输出一行 JSON。每组的 `bytes` 是合计字节数，`missing_bytes` 按缺失或长度不匹配的文件统计。
- `install` 可选 `huggingface` 或 `modelscope`，每行输出含 `file`、`done`、`total` 的 JSON。进度按整组累计，含已验证的复用文件。新文件在同目录临时写入，SHA-256 校验通过后才移入正式路径。失败时保留已验证的文件，重试会重下未完成的文件。若已有文件损坏，先将报错文件移出模型目录再重试。
- `select` 校验整组后才保存选择，成功返回与 `list` 相同的结构，失败保留原选择。安装和切换是两个独立操作。集成方通过 `selected_paths("pot")` 或 `selected_paths("live")` 获取本地识别目录与翻译文件。

模型目录优先使用 `--dir`，其次是 `VOXORA_MODELS`。未指定时 macOS 使用 `~/Library/Application Support/Voxora/models`，Windows 使用 `%LOCALAPPDATA%\Voxora\models`，Linux 使用 `$XDG_DATA_HOME/voxora/models` 或 `~/.local/share/voxora/models`。上面的快速开始脚本仍默认使用当前目录下的 `models`。已有这套本地权重时，可以把应用的 `VOXORA_MODELS` 指向该目录，避免重复下载。

### 重用模型

可以在同一终端设置路径，三个项目都支持这两个变量。请从 Core 仓库目录运行下面两行。

```sh
export VOXORA_ASR="$PWD/models/whisper-small"
export VOXORA_MT="$PWD/models/Hy-MT3-1.8B-Q4_K_M.gguf"
```

| 选项 | 用途 |
| --- | --- |
| `--source auto` | 默认对每个片段检测语言。已知语种建议固定为 `ja`、`en` 等 Whisper 语言代码，尤其是短句 |
| `--target zh` | 默认简体中文。运行 `voxora-core languages` 查看可选目标语言 |
| `--asr-device cpu` | 识别默认 CPU INT8。已配置兼容 CUDA 和 cuDNN 的 NVIDIA 机器可试 `cuda` 和 FP16 |
| `--asr-device mps` | Apple Silicon 上的实验性 Metal 加速，测试环境为 CTranslate2 4.9.5，使用 FP16。首次识别需要预热，遇到兼容问题可改回 cpu |
| `--context` | 翻译时参考紧邻的上一句原文。适用于同一场景中的连续对白，默认关闭 |
| `--smart` | 文件翻译前按源语言合并相邻的未完短句，默认关闭。可与 `--context` 分别开启 |
| `--mt-gpu-layers -1` | 尝试将翻译模型放到可用的 GPU。设为 0 请求 CPU 推理。加速能力取决于 llama.cpp 编译选项和系统设备权限 |

### 互译与同语种转写

简体中文 `zh`、英语 `en`、日语 `ja` 和韩语 `ko` 可互为源语言和目标语言。下列命令沿用上面设置的模型路径。

```sh
voxora-core translate english.mp4 --source en --target ja --context --bilingual
voxora-core translate japanese.mp4 --source ja --target en
voxora-core translate chinese.mp4 --source zh --target ja
voxora-core translate english.mp4 --source en --target en
```

最后一条只输出英文原字幕。文件和实时会话仍初始化两个模型，识别语种与目标相同的片段会跳过翻译推理。双语 SRT 对相同文本只写一行。`auto` 只用于输入。源语言还可传入 Whisper 支持的其他代码，翻译质量取决于模型对该语言的支持程度。

`voxora_core.translation.LANGUAGES` 维护语言代码及中文名称。接入已被 Whisper 和翻译模型支持的语言时，向此表添加对应项，并用该语言的语音样本验证两个方向。命令行和 `python -m voxora_core languages --json` 共用此表。后者输出仅含 `code` 和 `name` 的对象数组，可在构建客户端时读取，无需模型或推理依赖。使用构建期语言列表的客户端需要重新构建。

### 文件翻译中的短句合并

```sh
voxora-core translate english.mp4 --source en --target zh --smart --bilingual -o review.srt
```

`--smart` 在一个解码窗口内，将相邻且间隔为 0–250 毫秒的未完片段合成一条再翻译。新字幕保留第一条的开始时间和最后一条的结束时间，合并后最多 9 秒。原有长句不会被截短。

- 英语尝试接续介词、连接词、被拆开的专名或小写开头的后半句。
- 中文尝试接续数值与单位、数量陈述和部分时间短语。保留原始识别的数字，不推算年份。
- 日语只在部分助词后尝试接续，遇到明显的短答或改口则保留分行。

使用 `--source auto` 时按每个窗口检测到的语言应用规则。同语种转写、其他语言和实时 PCM 保持原有断句。该功能不识别说话人，快速问答仍可能误合并。需要严格保留逐条时间码时请关闭此选项。

### Python

```python
from voxora_core import Pipeline, write_srt

session = Pipeline(
    "models/whisper-small", "models/Hy-MT3-1.8B-Q4_K_M.gguf", source="ja", target="zh"
)
write_srt(session.transcribe("movie.mp4"), "movie.srt", bilingual=True)
```

`session.transcribe_pcm(pcm, offset_ms)` 接收 16 kHz 单声道、有符号 16 位小端 PCM 字节。传入整段短句和首个样本的毫秒位置。两个入口都依次返回 `Cue(start_ms, end_ms, source_text, target_text)`。同一会话复用模型，顺序调用。

`session.transcribe(path, smart=True, progress=on_progress)` 启用文件短句合并。两个关键字参数都可省略。迭代器完成每个音频窗口后调用一次 `on_progress(processed_ms)`，传入该窗口在媒体时间轴上的结束毫秒，包括没有字幕的静音窗口。回调抛出的异常会终止处理。

#### 单独翻译已识别文本

已有日文或英文字幕时，可以只加载一次翻译模型，直接调用 `translate_text`。它返回当前条目的译文，`previous` 可传入紧邻的同语种原文。已有 `Pipeline` 时可复用 `session.mt`。

```python
from llama_cpp import Llama
from voxora_core import translate_text

mt = Llama(model_path="models/Hy-MT3-1.8B-Q4_K_M.gguf", n_ctx=2048, n_gpu_layers=-1)
print(translate_text(mt, "At noon.", source="en", target="ja", previous="When?"))
print(translate_text(mt, "どこですか？", source="ja", target="zh"))
```

纯文本调用不运行 Whisper。未给出源语言时，由翻译模型从原文判断语言。要保证同语种直出，请显式传入相同的 `source` 和 `target`。

#### 技术字幕与术语表

可以直接用 [AI 英译中示例](examples/ai-en-zh.json) 试译。编辑这个 JSON 文件可以添加产品名、专业用语或网络用语。按领域和翻译方向分开维护，选择匹配当前内容的词表。例如讲大模型时用 `token` → “词元”，讲登录流程时把更具体的 `access token` → “访问令牌”。

```sh
voxora-core translate talk.mp4 --source en --target zh --glossary examples/ai-en-zh.json
```

命令沿用已配置的本地模型路径。词表在开始翻译时加载一次，修改后重新启动该任务即可。词表与 `--context` 独立，同语种转写跳过词表。英语词条忽略大小写，可匹配简单的复数词尾 s。完全重复或仅大小写不同的词条都会报错。

给同一翻译方向复用一份本地词表。也可以用 `Glossary.load(Path("terms.json"))` 加载 UTF-8 JSON 对象，或将词表传给 `Pipeline(..., glossary=terms)` 和 `Pipeline.from_engines`。

```python
from voxora_core import Glossary, translate_text

terms = Glossary({"memory footprint": "内存占用", "pixel": "像素"})
print(translate_text(mt, "Check the memory footprint.", source="en", glossary=terms))
```

一份词表允许 1 至 64 对单行术语，单项最长 48 字符。每条字幕最多把 6 个命中词交给翻译模型，同位置优先匹配较长的词。提示会影响译文，不能保证模型一定采用指定词，也无法恢复识别时漏掉的词。字幕历史不保存提示。

实时英语翻译开启前文时，如果新句开头连续三个词在上一句中出现过，这次翻译会略过前文。相似句式常用来对比不同事物，给小模型重复展示同一开头容易让它照抄上一句的结尾。这项判断保留当句的术语提示和原始识别记录，不影响文件翻译。

显式指定英语原声后，翻译前会把屏幕尺寸语境下的成对读数（如 `nineteen twenty by ten eighty pixels`）整理为数字。开启上下文时，日语或中文在年份后切开十一月、十二月的读法，可在相邻 480 毫秒内补全下一条的月份。这不会更新上一条已发布的字幕。两项处理都保留原始识别结果，同语种字幕仍原样输出。

#### 实时人声检测和跨段去重

Live 使用 `voxora_core.vad.SileroVAD()` 检测人声。每个流单独创建检测器，每次传入连续 512 个样本（32 毫秒、1024 字节），返回当前帧的人声概率。切换来源后需重建检测器或调用 `reset()`。复用 faster-whisper 1.2.1 自带的 Silero V6 ONNX 权重，运行在 CPU 上，无需另下载模型。重叠的旧音频只用于识别，同一帧只送入检测器一次。

对已经过人声检测的实时片段，使用 `session.transcribe_pcm(pcm, offset_ms, live=True, overlap_ms=shared_ms)` 跳过第二次分段。`offset_ms` 是包含重叠部分的实际起点，`shared_ms` 为与上次送入识别的音频真正重合的毫秒数，首次传 0。有重叠时才计算词级时间。仅当新片段开头的词落在上一窗口同语种字幕已覆盖的时间内，且与原文末尾吻合时，才在翻译前去除这些词。不同转写、时间估计偏差或译文补全仍可能造成重复。去重不依赖翻译上下文开关。文件识别和默认 PCM 接口继续使用原有的离线检测。

实时重叠片段采用单次束搜索，避免模糊尾音触发多次随机采样、拖慢后续对白。这个选择也会减少低置信度语音的纠错机会。其余片段保留 faster-whisper 默认的重试策略。

#### 提前识别，确认后再翻译

等待停顿时可以调用 `recognize_live`，在当前已确认的上下文上完成一次识别和跨段去重。返回的 `LiveRecognition` 包含语种及不可变的 `(开始毫秒, 结束毫秒, 原文)` 片段序列。此时没有执行翻译，也没有更新已提交的字幕历史。若说话人继续说，直接丢弃候选并用完整音频重新识别。

```python
from voxora_core import InferenceTiming

timing = InferenceTiming()
candidate = session.recognize_live(pcm, offset_ms, overlap_ms=shared_ms, timing=timing)
# 由调用方确认断句和候选仍然匹配后，再提交一次。
for cue in session.commit_live(candidate, timing=timing):
    print(cue.target_text)
```

同一会话按顺序操作。提交时迭代到结束，再处理下一窗口。每次只提交一个候选，其余基于旧历史产生的候选都应丢弃。候选识别立即执行，等待确认的时间不计入模型耗时。每次试算各用一个计时对象，复用同一候选时将其计时对象传给 `commit_live`。正常的 `transcribe_pcm(..., live=True)` 仍然逐条识别和翻译。

使用 MPS 和自动语种的实时 PCM 窗口，会先按 Whisper 解码使用的帧范围检测语言。与原检测范围相比，这会去掉末尾一帧，判定置信度低于 0.80 时再按原范围检测。只有特征矩阵完全相同时，解码才会复用本次检测的编码结果。缓存属于当前窗口，权重仍由同一个模型共享，不跨片段沿用上一句的语种。边界附近的语种判断仍可能受末帧影响。指定源语言、文件转写、CPU 和 CUDA 路径不变。

对于只用来预览的短语，可以使用 `Pipeline.recognize_live(..., draft=True)`。它将 Whisper 限制为单路径解码、单次采样，最多生成 48 个新 token，避免残词反复重试而阻塞定稿。这种结果可能不完整，请勿交给 `commit_live`。可能用作正式字幕的预识别需保留默认参数。

应用若已加载兼容的本地模型，可用 `Pipeline.from_engines(asr, mt, source="ja", target="zh", context=True)` 复用引擎并创建独立的会话历史。识别引擎须提供兼容 faster-whisper 的 `transcribe`，翻译引擎须提供兼容 llama-cpp-python 的 `create_chat_completion`。调用方管理模型生命周期和访问顺序。

#### 单个 PCM 窗口的推理耗时

每个窗口可传入一个新的 `InferenceTiming`。默认不计时。计时只随迭代推进，不会额外识别或翻译。正常迭代结束后读取完整结果，提前停止只会得到已经执行的部分。

```python
from voxora_core import InferenceTiming

timing = InferenceTiming()
for cue in session.transcribe_pcm(pcm, offset_ms, live=True, timing=timing):
    print(cue.target_text)
print(timing)
```

计时使用单调时钟，只记录数值。各耗时字段为浮点毫秒。

| 字段 | 范围 |
|---|---|
| `prep_ms` | Core 将 PCM 转成归一化浮点样本 |
| `asr_setup_ms` | 调用 Whisper 的 `transcribe`，直到返回片段迭代器与音频信息 |
| `asr_decode_ms` | 逐次取出 Whisper 片段的累计耗时，含确认迭代结束的最后一次调用 |
| `mt_ms` | 实际调用翻译的累计耗时 |
| `mt_calls` | 翻译调用次数，含失败的尝试。同语种直出时翻译耗时和次数均为零 |

这些数值不含实时采集、等待断句、排队、字幕后处理、调用方消费间隔或浮窗绘制。评估观看延迟时还要记录实际句尾和显示时刻。

#### 在 Apple Silicon 上对照 CPU 与 MPS

比较时请用相同的模型、音频与源语言。可以去掉 `--context` 单独评估上下文的影响。

```sh
voxora-core translate movie.mkv --source ja --asr-device mps --context --bilingual -o movie.mps.srt
```

SDK 设置 `Pipeline(..., asr_device="mps", context=True)` 即可启用。一个启用上下文的会话应按时间顺序接收同一来源的 PCM，切换实时来源时请使用新会话。运行时会在当前进程中调用 ONNX Runtime 的遥测关闭接口。模型与音频均在本机处理。

## 处理流程与边界

1. PyAV 解码本地媒体的首条音轨。根据媒体显示时间分段，缓冲约 24 秒，优先在尾部 4 秒内音量较低处切开。长句仍可能被切断。
2. faster-whisper 做语音活动检测和识别，保留时间偏移。时间戳为模型估计值。多音轨选择、跳转调度和字幕缓存尚未实现。
3. Hy-MT3 通过本机 llama.cpp 逐段翻译，源语言与目标语言相同时复用原文。使用 `--context` 时只传入同语种、时间不重叠且间隔不超过 2.5 秒的上一句原文。新文件会清空历史。尚未结合画面校对。建议检查人名、数字和专业名词。

模型路径只接受本地文件。本仓库不包含模型权重。使用前请阅读 [Whisper Small](https://huggingface.co/Systran/faster-whisper-small) 和 [Hy-MT3 1.8B GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) 各自的使用条款。PyPI 上的同名 `voxora` 包与本项目无关。

## 验证

在已安装上述依赖的环境中运行 `python -m unittest discover -s tests -v`。测试不需要联网或模型。音频测试使用真实解码器，翻译接口测试使用固定结果。校验本机模型时可额外运行以下命令检查跨分段同步。

```sh
voxora-core translate sample.mp4 --source en --bilingual -o sample.review.srt
```

选一段开头与第 28 秒各有一句话的素材，确认中间静音后字幕仍然对应第二次发声。预览阶段建议同时记录完整耗时和实际播放时的出字时间，避免把批量处理速度当作实时延迟。

要复测不同语言方向的字幕效果，请参考[多语言回归评测](tools/benchmark.md)。

### 实时译文更新

`translate_text(..., on_update=callback)` 和 `Pipeline.commit_live(..., on_update=callback)` 可以用本地模型流式输出。回调接收当前一条字幕的累计译文，每次替换原文案。只将返回值或迭代产出的 Cue 作为完成的字幕。生成中途截断时丢弃未完成的内容。未传回调时仍走整条翻译。

长句中途可用 `pipeline.preview_live(recognition, on_update=callback)` 试译已经收到的音频。请在同一线程依次消费各次识别和翻译。预览会引用已确认的上文，预览内的多条字幕也可互为上下文。它不会更新正式翻译历史或覆盖上次的重叠去重记录。等后续音频到齐后重新识别整窗，并只对最终识别调用一次 `commit_live`。预览可能改写数字和否定词，请在界面标明状态并支持整条替换。

试译两次时，可以将同一窗口不同长度音频的两份完整试译传给 `voxora_core.agreement.stable_prefix(earlier, later)`。它返回两者共有的可显示前缀，避开截断的英文单词、韩语词和小数。少于两个字母或数字（含汉字、假名）时返回空串。若返回空串就等下一次正式更新。两次结果一致也可能出错，尤其是语序变化和口头改口，仍需以整窗结果为准。

低延迟试验可使用 `adaptive_prefix(earlier, later, source_agrees=..., retry=...)`。先取一致的译文前缀。若译文暂时不一致，但两次原声识别开头一致或长句已经重试，可展示较短的暂定开头。两次音频必须来自同一窗口，后一段包含新到达的语音。调用者要把输出标成草稿，不能存入正式记录。英文缩写保留完整单词，以免把否定词截成肯定。
