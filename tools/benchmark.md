# 本地多语种文件评测

使用同一批本地文件，分别验证原始断句、智能断句和前文对照。每组独立启动一个进程，完成后才运行下一组。无需联网。建议把清单、原片和结果放在仓库外。

在安装了 Core 推理依赖的环境里，从仓库根目录运行。先准备 UTF-8 清单，例如 `../clips/cases.json`。

```json
[
  {
    "id": "trip",
    "media": "travel.mp4",
    "source": "en",
    "targets": ["en", "zh", "ja"],
    "checks": {
      "zh": [["地铁", "地下铁"], ["机场"]],
      "ja": [["地下鉄"], ["空港"]]
    }
  }
]
```

- `id` 用于文件名，首字符为英文字母或数字，其后还可使用下划线和连字符。全清单内忽略大小写后仍需唯一。
- `media` 使用绝对路径或相对清单文件的路径。`source` 和 `targets` 使用 `voxora-core languages` 列出的语言代码。源语言也可用 `auto`，固定语种便于复现。
- `checks` 可省略。每个目标语言下按信息点分组，一组中任一候选词出现在任意单条目标字幕内就计一次，忽略大小写。分组不传给模型。

```sh
python tools/benchmark.py ../clips/cases.json \
  --asr models/whisper-medium --mt models/Hy-MT3-1.8B-Q4_K_M.gguf \
  --asr-device mps --output ../runs/trip-01 --bilingual
```

模型与输出路径按执行目录解析。识别设备默认 `cpu`，Apple Silicon 可显式选择 `mps`，有兼容显卡时可选 `cuda`。省略 `--bilingual` 只写目标字幕。每轮使用新的输出目录，避免覆盖。

| 文件名后缀 | 智能断句 | 参考前文 |
| --- | --- | --- |
| `base` | 关 | 关 |
| `smart` | 开 | 关 |
| `context` | 开 | 开 |

显式同语种仅跑 `base` 转写。示例共跑七组，产生 `trip-en-base.srt`、`trip-zh-smart.srt` 等字幕和两份汇总。

- `summary.csv` 每完成一组追加一行。耗时单位为秒。`load_s` 为初始化模型耗时，`process_s` 从加载完成算到文件写完，包含解码、识别、翻译、关键词检查和写入。`first_s` 是加载完成到产出第一条字幕的时间。静音文件可能得到零条，首条时间留空。文件按最快速度处理，实时播放延迟需另测。
- `peak_rss_mib` 是该子进程整个生命周期至写完字幕的最大常驻内存，单位 MiB。macOS 与 Linux 可用，其他平台留空。系统缓存和内存映射会影响数值，显存需求需另测。
- `summary.json` 全部完成后写入。还记录模型目录名、翻译模型文件名、识别设备、双语选项、原始关键词组及每组首次命中的字幕序号 `matched_cues`（从 1 起，未命中为 `null`）。无关键词组时 `hits` 与 `checks` 留空。

`hits/checks` 仅衡量关键词覆盖。错误的主语、否定或年份也可能命中，正确的同义表达也可能漏计。比较同一条件下的输出，按序号回看原声、译文和时间轴，重点复核漏译、重复、数字与指代。要观察波动，请用相同输入重复运行。

在不加载模型的情况下验证工具本身可运行 `python -B -S tools/test_benchmark.py`。
