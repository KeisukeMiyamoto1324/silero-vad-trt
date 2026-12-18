# Silero VAD CPU

Silero VAD v6.3で音声ファイルやNumPy配列から発話区間を検出するPythonライブラリです。16 kHzモデルを同梱し、CPUとPython 3.12以降で動作します。インストール後はオフラインで推論できます。

## インストール

```bash
python -m pip install .
```

## 発話区間の検出

```python
from silero_vad_cpu import SileroVADClient, SpeechOptions

client = SileroVADClient()
result = client.audio.vad.create(
    file="speech.wav",
    options=SpeechOptions(threshold=0.5, min_silence_duration_ms=100),
)
for segment in result.segments:
    print(segment.start, segment.end)
```

区間の開始・終了は秒単位です。`result.probabilities` は先頭から32 msごとの発話確率です。末尾の短いフレームはゼロで補います。クライアントを再利用するとモデルセッションの初期化は一度で済みます。

WAVやFLACのパスに加え、`file=waveform, sample_rate=48000` のように配列を渡せます。配列は `(samples,)` または `(samples, channels)` で、型は正規化済みの `float32` / `float64` またはPCMの `int16` です。複数チャンネルは平均し、16 kHzへ変換します。

```python
results = client.audio.vad.create_batch(
    files=["first.wav", "second.wav"],
    workers=8,
)
```

録音単位で並列処理し、入力順で結果を返します。`sample_rate` はバッチ内の配列のみに適用し、ファイルはそれぞれのサンプルレートで読み込みます。発話の最短時間、無音の最短時間、区間の余白は `SpeechOptions` で変更できます。

## CPU最適化

公式v6.3シーケンスモデルの周波数変換をNumPyの実数FFTに置き換え、エンコーダーの畳み込みをONNX Runtimeの行列積で実行します。既定では128フレーム（4.096秒）をまとめて推論し、ブロック間で音声コンテキストとLSTM状態を保持します。録音ごとの推論は単一CPUスレッドで動き、バッチでは独立した録音を並列処理します。`SileroVADClient(block_frames=128)` の値で処理単位を調整できます。

## ベンチマーク

```bash
python -m pip install -r requirements.txt
python -m benchmarks.run --data data --reference frame sequence --workers 1 8 --output outputs/vad.json
```

`--reference` は公式モデルをGitHubから取得してSHA-256を照合します。取得済みの場合は `--reference-dir` でモデルのあるディレクトリを指定できます。モデル初期化とウォームアップを除き、推論時間にはフレーム化から確率出力まで、バッチ時間には音声の読み込みと区間検出も含めます。`--trials 3` で繰り返し計測の中央値を出力します。

`data/ja_audio_wav` の128件、計32時間56分12秒を AMD Ryzen Threadripper PRO 9975WX、ONNX Runtime 1.32.0、Python 3.12.16で計測しました。

| 推論方式 | 推論時間の合計 | 本ライブラリの高速化倍率 |
| --- | ---: | ---: |
| 公式フレームONNX | 166.44秒 | 7.04倍 |
| 公式シーケンスONNX | 94.05秒 | 3.98倍 |
| 本ライブラリ | 23.65秒 | — |

録音を4グループに分け、各グループを別々のCPUコアに固定して、単一スレッドで同時に計測しました。表は各グループの推論時間の合計です。発話確率の最大絶対差は約0.000182で、既定設定の発話区間は公式モデルと全128件で一致しました。[推論の計測記録](benchmarks/ja-audio-inference.json)

| バッチ処理 | 1ワーカー | 4ワーカー | 8ワーカー | 12ワーカー |
| --- | ---: | ---: | ---: | ---: |
| 全128件の処理時間（3回の中央値） | 25.88秒 | 7.38秒 | 4.67秒 | 4.12秒 |

バッチの実行時は `taskset -c 8-19` でCPUを指定し、`--batch-only --workers 1 4 8 12 --trials 3` を使用しました。[バッチの計測記録](benchmarks/ja-audio-batch.json)

## モデル

同梱モデルはSilero VAD v6.3の `silero_vad_16k_sequence.onnx` を変換したものです。[公式モデル](https://github.com/snakers4/silero-vad/tree/v6.3)、[同梱のMITライセンス](src/silero_vad_cpu/backend/models/LICENSE)

`python -m pip install -r requirements.txt` で開発用依存関係を導入すると、`python -m silero_vad_cpu.backend.export /path/to/silero_vad_16k_sequence.onnx` で変換を再現できます。
