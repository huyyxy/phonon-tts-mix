# 双音色合成与质检

在 Colab GPU 运行时安装系统包 `sox ffmpeg libsndfile1` 和 `requirements-audio.txt`。主 Notebook 会在独立 Python 环境安装匹配的 PyTorch 和 torchaudio。两个步骤分进程运行，切换到质检时会释放合成模型占用的显存。

在项目根目录执行，`ROOT` 指向含 `manifests/text.jsonl` 的 Drive 运行目录。

```bash
python -m data_prep.synthesize --root "$ROOT" --config configs/audio.json
python -m data_prep.quality --root "$ROOT" --config configs/audio.json
```

## 合成与恢复

[Qwen3-TTS CustomVoice](https://github.com/QwenLM/Qwen3-TTS#custom-voice-generate) 的 1.7B 模型支持批量合成和风格指令。默认男声 0 用 Uncle_Fu，女声 1 用 Serena。两者使用同一条新闻播报指令。语言按 `zh / en / mix` 映射到 `Chinese / English / Auto`，难点语料同样由 `lang` 决定。首批可先试听这两个音色的中文、英文和混读风格。合成脚本只接受文本，全部音频来自 Qwen3。

- 合成默认批量 4 条，T4 使用 fp16，L4 和 A100 使用 bf16。显存不足时可在任一步加 `--batch-size 1`。批量改变时采样结果可能变化。
- 每 16 条向 `audio/pending/` 提交一个临时 ZIP，每 128 条合并成一个 `audio/000000.zip` 等正式包。成员名为 `{id}.flac`，单声道、24 kHz、16 位。硬断线后重跑命令会跳过已提交的 ID，最多重做当前未提交的一组。最终 `audio/index.jsonl` 列出成员路径和 CRC32。
- 异常批次自动拆小，单条失败再换随机种子重试。持续失败会写 `audio/failure.json` 并暂停，避免漏句。怀疑文件损坏时用 `--verify-existing` 重跑合成，完整校验 ZIP 并重建损坏的包，再重跑质检。
- 同一运行目录只使用一个写进程。切换文稿、音色、模型、采样参数或分片大小时使用新的 `ROOT`，防止历史音频混入。

## 质检与结果

[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) 处理中文与混读，[Whisper large-v3](https://github.com/openai/whisper#python-usage) 处理英文。逐条转写，输入按 24 → 16 kHz 重采样。每四个 ZIP 缓存一次结果到 `qc/parts/`，默认约 512 条。断线后重跑会复用音频 CRC、模型选择和静音门限都匹配的转写结果。

中文及混读计算 CER，英文计算 WER。对照文本和转写统一做 NFKC、大小写折叠和标点清理，保留小数点、百分号和常用货币符号。英文缩写和数字的书写差异可能导致误拒，应查看拒绝记录。训练文本保留原标点。

保留误差率 ≤ 5%、时长 3–12 秒的样本。按 20 ms 窗计算 RMS，连续低于或等于 −45 dBFS 的时长超过 1.2 秒即拒绝，包括开头和结尾。短于 20 词的英文句子即使只错一词，也会超过阈值。

- `qc/accepted.jsonl` 供 Mimi 特征打包使用。
- `qc/rejected.jsonl` 保存转写、误差、时长、最长静音与全部拒绝原因。
- `qc/summary.json` 统计男女声各自通过的句数和小时数。质检可能改变原始配比，应据此估算补充语料量。
