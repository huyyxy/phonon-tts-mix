# 导入离线文本

只准备已经导出的 UTF-8 转写、句子或元数据。导入程序不下载任何语料，不解析录音路径，也不读取音频。训练语音全部由后续的 Qwen3-TTS 合成。建议先在本地把零散文本合并，再把 `sources/` 放到 Drive。

在项目根目录运行。示例中的输入路径对应各自的训练子集，按实际文件位置修改。

```bash
python -m data_prep.import_text --sources sources --category zh --format wenetspeech --input raw/WenetSpeech.json --limit 250000
python -m data_prep.import_text --sources sources --category zh --format aishell3 --input raw/aishell3/train/content.txt
python -m data_prep.import_text --sources sources --category zh --format jsonl --name clue-news --input raw/news-sentences.jsonl --field text
python -m data_prep.import_text --sources sources --category en --format libritts --input raw/LibriTTS-R/train-clean-100
python -m data_prep.import_text --sources sources --category en --format gigaspeech --input raw/GigaSpeech.json --limit 160000
python -m data_prep.import_text --sources sources --category en --format dailydialog --input raw/dialogues_train.txt
python -m data_prep.import_text --sources sources --category mix --format id-text --name talcs --input raw/talcs.txt
python -m data_prep.import_text --sources sources --category mix --format text --name asru2019 --input raw/asru-sentences.txt
python -m data_prep.import_text --sources sources --category mix --format jsonl --name rewrites --input raw/rewrites.jsonl
python -m data_prep.import_text --sources sources --category hard --format text --name difficult --input raw/difficult.txt
python -m data_prep.text --source sources --root runs/full --count 140000
```

每次生成 `sources/<类别>/<名称>.txt`，每行一个候选句。默认名称是格式名，每个来源或子集可分别指定 `--name`。已有文件不会被替换。中断后只需重新运行尚未完成的来源，单次转换从该来源开头读取。`--limit` 在读到指定数量的非空候选后提前结束，适合试跑。正式抽样时可去掉限制，避免偏向文件开头。最后的 `data_prep.text` 负责清洗、预估时长、去重、分层抽样和音色分配，导入数量要给过滤留出余量。

| 格式 | 输入约定 |
| --- | --- |
| `wenetspeech` | 用 ijson 逐段提取 [WenetSpeech 元数据](https://github.com/lhotse-speech/lhotse/blob/master/lhotse/recipes/wenet_speech.py) 的 `audios[].segments[].text`。有子集标记时仅取 S、M、L。 |
| `gigaspeech` | 从 [GigaSpeech.json](https://github.com/SpeechColab/GigaSpeech#metadata-walkthrough) 同层的 `text_tn` 读取文本，恢复逗号、句号、问号与叹号，跳过剩余的非语音标记。有子集标记时仅取 XS 到 XL 的训练条目。 |
| `aishell3` | 从 [AISHELL-3 的 content.txt](https://github.com/lhotse-speech/lhotse/blob/master/lhotse/recipes/aishell3.py) 去掉文件名和制表符，取交替出现的字和拼音中的字。 |
| `libritts` | [LibriTTS-R](https://www.openslr.org/141/) 可传单文件或目录。逐目录优先取 [*.trans.tsv](https://github.com/lhotse-speech/lhotse/blob/master/lhotse/recipes/libritts.py) 第三列，缺失时读取 [*.normalized.txt](https://github.com/pytorch/audio/blob/main/src/torchaudio/datasets/libritts.py)。 |
| `dailydialog` | 读取 [DailyDialog](https://huggingface.co/datasets/roskoN/dailydialog/blob/main/dailydialog.py) 中用 `__eou__` 分隔发言的纯文本对话文件，逐轮拆开。 |
| `text`、`id-text`、`jsonl` | 一行一句、一行 ID 加空白再加一句，或一行一个对象且 `--field` 指定顶层字符串字段。CLUECorpus、ASRU-2019 和 TALCS 使用这些导出格式。长文章先切句，保留原有标点，避免把标题、标签或说话人编号读出来。 |
