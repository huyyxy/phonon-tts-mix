# Mini-Phonon · Colab 训练版

从中文、英文和混读文本出发，用 Qwen3-TTS 合成两个固定播音员的语音。SenseVoice 和 Whisper 逐句转写质检，冻结的 Mimi 提取连续帧。从头训练的部分只有 FlowLM、双音色向量、停止预测和标准条件流匹配头。文本直接用 SentencePiece BPE，无 G2P、外部说话人编码器或真实录音输入。

## 在 Colab 开始

首次使用时，在本地用 Python 3 生成 Colab 项目包。打包只需要标准库。

```bash
git clone https://github.com/huyyxy/phonon-tts-mix.git
cd phonon-tts-mix
python3 scripts/package.py
```

1. 将 `dist/mini-phonon.zip` 放入「我的云端硬盘 / Mini-Phonon」，用 Colab 打开 [colab_pipeline.ipynb](notebooks/colab_pipeline.ipynb)。仅上传 Notebook 也可以，第二节会提示选择项目包。
2. 选 GPU 运行时，保持 `MODE="pilot"`、`START="auto"`，依次运行并授权挂载 Drive。试跑从 [40 句原创文稿](examples/pilot.jsonl) 开始，实际调用 Qwen 和 ASR。试跑最多训练 10 步，只检查链路。请先调低音量，注意区分第 4 节的教师原音和第 8 节的学生模型试听。
3. 正式批次可直接将仓库中的 [14 万句文字语料](data/corpus.jsonl) 复制到 Drive 的 `Mini-Phonon/sources/corpus.jsonl`。如需使用自己的语料，按 [文本导入说明](docs/sources.md) 备好 UTF-8 转写，放在 `Mini-Phonon/sources/{zh,en,mix,hard}/`。或使用单个 `Mini-Phonon/sources/corpus.jsonl`。每行一个对象，例如 `{"category":"mix","text":"请把这次 design review 的会议记录发给所有参与项目的同事。","source":"rewrites"}`。Colab 项目包不含正式语料、音频或模型权重。
4. 切换 `MODE="full"`，设置 `FULL_COUNT` 为 120,000–150,000 范围内 40 的倍数，默认 140,000。需有足量去重后、预估时长合适的候选句，中文 40%、英文 35%、混读 20%、难点专项 5%。每类按预估时长配对后各分配一半给男女声。第 5 节显示**通过质检后**的时数与分布。200–300 小时是目标，具体取决于语速、句长和通过率。
5. 重连时保留相同的模式和 `RUN_NAME`，重新运行。若只想试听，选 `START="infer"`。变更文稿、音色、分词器或模型配置时换一个批次名。不要同时开启两个写入同一批次的运行时。

首次安装会下载 PyTorch、合成器、识别器及 Mimi 权重。脚本用独立 Python 3.12 环境，阶段切换时子进程退出并释放显存。训练时仅读取本地缓存。详见 [Colab 关于挂载 Drive、I/O 与运行时的说明](https://research.google.com/colaboratory/faq.html) 和 [PyTorch 配套版本](https://pytorch.org/get-started/previous-versions/)。

## 存储和恢复

`ROOT` 指向 `/content/drive/MyDrive/Mini-Phonon/runs/<模式>-<批次名>`。当训练语音总长为 200–300 小时，16 位单声道 24 kHz 的未压缩音频约 34.6–51.8 GB，实际 FLAC 体积随内容而变。512 维 FP16 原始特征约 9.2–13.8 GB，另计封装、缓存、临时文件、模型及检查点。先按试跑实测体积估算 Drive 和本地空间。

| 输出 | 作用与恢复粒度 |
| --- | --- |
| `manifests/text.jsonl` | 清洗、分层抽样、固定 ID 与音色。句数或类别不足会报告缺额 |
| `tokenizer/bpe.model` | 7,000 词，支持 6,000–8,000，含字节回退。小样本模式允许缩小。短时分词训练按整次提交，已有匹配结果自动复用 |
| `audio/*.zip` | [合成与质检](docs/audio.md)。男声 0 为 Uncle_Fu，女声 1 为 Serena。每 16 句提交，每 128 句合并，已提交 ID 不重复合成 |
| `qc/parts/`、`qc/accepted.jsonl` | 每 4 个音频包缓存转写。过滤 CER/WER 超过 5%、连续静音超过 1.2 秒或时长不在 3–12 秒内的样本 |
| `features/*.pt` | 每 1,200 条一片及一个校验记录。断开后只重做未提交或损坏的片，`index.json` 在全部完成后写入。训练前校验 SHA-256 再复制到本地 |
| `checkpoints/`、`previews/` | [训练与恢复](docs/train.md)。每 2,000 次更新及停止时保留检查点和六段试听。默认保留最近 3 个检查点。最多丢失未提交的工作 |
| `listening/` | 自定义句子的流式输出 |

## 主要命令

以下命令从项目根目录运行。Notebook 已按顺序调用。正式 Linux 训练环境使用 Python 3.12、PyTorch 和 torchaudio 2.8.0。安装系统包 sox、ffmpeg 和 libsndfile1 后可用 `python -m pip install -r requirements-colab.txt`。本地训练测试无需 Qwen 和 ASR 权重。

```bash
ROOT=/content/drive/MyDrive/Mini-Phonon/runs/full-v1
LOCAL=/content/mini-cache/full-v1
python -m data_prep.text --root "$ROOT" --source /content/drive/MyDrive/Mini-Phonon/sources --count 140000
python -m tokenizer.train --root "$ROOT" --vocab-size 7000
python -m data_prep.synthesize --root "$ROOT" --config configs/audio.json
python -m data_prep.quality --root "$ROOT" --config configs/audio.json
python -m data_prep.features --root "$ROOT" --shard-size 1200 --batch-size 8
python -m train.run --root "$ROOT" --local "$LOCAL" --config configs/train.json
python -m infer.stream --root "$ROOT" --speaker-id 1 --steps 8 --text "下午的 workshop 提前半小时开始。" --output "$ROOT/listening/demo.wav"
```

## 模型和推理边界

[模型细节](docs/model.md) 介绍训练移位、补齐掩码、停止头和逐层 KV 缓存。默认 FlowLM 为 6 层、384 维，含词表的主干约 11.16M，流匹配头约 1.84M，共约 13.00M 个可训练参数。此数字不包含冻结的 Mimi。推理仍需下载并载入约 385 MB 的 [Kyutai Mimi 权重](https://huggingface.co/kyutai/moshiko-pytorch-bf16/blob/main/tokenizer-e351c8d8-checkpoint125.safetensors)。只下载该编解码器文件。可用环境变量 `MINI_MIMI_PATH` 指向相同的本地 safetensors，加载时核对哈希。

按 [Moshi 的 Mimi 接口](https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/compression.py) 用 `encode_to_latent(..., quantize=False)` 得到 12.5 Hz、512 维量化前浮点帧。解码时先反标准化，再经原装量化器和有状态解码器。模型对每个连续帧做 6–8 步欧拉采样。一次输入完整短句，逐包输出音频，默认上限 12 秒。80 毫秒是每包的音频长度，首包延迟和实时率需实测。长文先按句拆分。

```python
from pathlib import Path
from infer.stream import load_model, Synthesizer

root = Path("/content/drive/MyDrive/Mini-Phonon/runs/full-v1")
model, stats = load_model(root)
tts = Synthesizer(model, root, stats)
for packet in tts.stream("今天的 podcast 介绍了几种新的录音方法。", speaker_id=0):
    print(packet.shape)  # 每次 1920 个 float32 PCM 采样点，24 kHz 单声道
```

## 开发验证与打包

```bash
python -m pip install -r requirements-colab.txt pytest nbformat
python -m pytest -q
# 可选实际 Mimi 集成测试，先把 MINI_MIMI_PATH 设为官方权重的绝对路径
python -m pytest -q tests/test_pipeline.py
python scripts/package.py
```

离线测试使用测试信号、模拟合成器与识别器，覆盖数据清洗、续传、损坏修复、特征、模型和断点恢复。带权重的集成测试另行比较 Mimi 流式与整句解码，并检查两种音色的 WAV 格式。合成音质与模型收敛需用真实试跑和后续训练试听判断。修改项目后重建 ZIP 并替换 Drive 内的同名项目包。

## 许可证

本仓库代码采用 [MIT 许可证](LICENSE)。外部模型、权重和数据集各自遵循其原有许可。
