# Claude Music

[English](README.md) | **日本語**

Claude のための耳と手。音楽を**聴き**、音楽を**書く**ための [Claude Code](https://claude.com/claude-code)
スキルと、その裏で動くツール群です。

言語モデルは音を聴くことができません。Claude Music は録音を、モデルが読める文章と画像に変えます。Python で楽譜を書き、
サンプリング音源と歌声でレンダリングしてミックスし、できあがった音を同じツールで聴き直して確かめることもできます。
スキルは、これらのツールの使い方と、それぞれをどこまで信用してよいかをエージェントに教える手順書です。
裏で動く Python パッケージの名前は `musicears` で、以下のコマンドに出てくるのはこの名前です。

スキル本体の手順書と参考ガイドは英語で書かれています（Claude が読むためのものです）。Claude への依頼と返事は
日本語でかまいません。

## できること

- **聴く**：コマンド一つで解析モデルを録音にかけ、テキストのレポートを書き出します。内容は、区間ごとのテンポ、拍子、
  調とピッチクラスの分布、コード、楽器クラスごとの音符、楽器タグと楽器ごとの存在スコア、繰り返し区間（旋律線・
  音高の内容・コード進行の三つの検出器）、演奏の計測（テンポの伸び縮み、スウィング、強弱、アーティキュレーション、
  ドラムパターン）と音作りの計測（ラウドネス、スペクトル、ノイズとハム、ステレオ、定位）、音源分離とステムごとの
  タグ・タイミング、歌の旋律、単語ごとの時刻つきの歌詞、小節ごとの一覧です。半音ごとにラベルの付いたレーンを持つ
  スペクトログラム画像で、任意の箇所を詳しく見ることもできます。
- **作曲する**：楽譜は Python で書きます（小節線チェック付きの音符テキスト、テンポの漸次変化、拍子と調の変更、
  意図した和声、強弱カーブ、しゃくりとフォール、音色の切り替え、スウィング、シード付きのヒューマナイズ、使い回せる
  伴奏・ベース・ドラムのパターン、西洋音階と日本の音階）。静的チェック（音域、単音楽器に書かれた和音、平行五度・八度、
  強拍の非和声音、低音域の濁った配置）を通したうえで、インストール済みのサンプリング音源（オーケストラ、
  グランドピアノ、ジャズベース、ギターとドラム、三味線、太鼓。音域と音高を鍵盤一つずつ確認済み）または
  General MIDI の SoundFont でパートごとにレンダリングし、ラウドネス目標に合わせてミックスして、MIDI・WAV・MP3 に
  書き出します。歌詞つきの歌パートは、書いた音高とタイミングどおりに合成します。中国語（普通話）と英語は
  SoulX-Singer（フレーズごとにシードを固定するので再現でき、別テイクも選べます）、日本語は VOICEVOX エンジンです。
- **聴き直して確かめる**：`verify` はレンダリングしたミックスを同じモデルで聴き、聞こえた内容を楽譜と比べます
  （拍、小節頭、コード、ピッチクラスの分布、セクションごとの旋律の聞こえやすさ）。`dev/check_singing.py` は、
  歌パートの音高を書いた音符と、聞き取れた言葉を歌詞と、フレーズごとに照合します。聴き手の判定は、
  フィードバックログとして対象の曲のそばに残ります。

## 使い方

下のセットアップが済んだら、いつもどおり Claude Code に話しかけてください。音声や動画のファイルを渡したとき、
あるいは音楽を頼んだときに、スキルが読み込まれます。

- 「`song.mp3` を聴いて。調とテンポは？ サビのコード進行は？」
- 「1:19 で旋律を弾いている楽器は何？」
- 「この録音の旋律を音符に書き起こして。」
- 「吹奏楽のための 2 分のマーチを書いて。書いたら聴き直して、聞こえてこないところを直して。」
- 「VOCALOID 風の歌声で、日本語の曲を書いて。」

Claude は自分でツールを実行し、レポートと画像を読み、結論のうちどれが強い根拠に基づき、どれが推測なのかを伝えます。
同じツールは手動でも実行できます。

```
# 聴く
.venv_models/Scripts/python -u -m musicears.listen song.wav --out listen/song
.venv/Scripts/python -u -m musicears.views song.wav listen/song/view 30 38 --beats listen/song/beats.json
.venv_models/Scripts/python -u -m musicears.segment song.wav listen/song 78.7 81.8

# 作曲する（examples/ と skill/claude-music/references/compose-api.md を参照）
.venv/Scripts/python -u -m musicears.compose.build examples/night_ferry.py
.venv/Scripts/python -u -m musicears.compose.verify examples/night_ferry.py
```

## どのくらい正確か

合成した多楽器の 9 曲によるブラインドテスト（採点まで正解は見せない）。条件ごとに 3 曲です。

| 項目 | テキストレポート | 画像 | 両方 |
|---|---|---|---|
| テンポ、拍子、調、形式 | 1.00 | 1.00 | 1.00 |
| コード（根音と長短） | 0.99 | 1.00 | 1.00 |
| 旋律の音符、10 秒の区間（F1） | 0.62 | 0.79 | 0.96 |
| 旋律を担当する楽器（名前の完全一致） | 0.56 | 0.67 | 0.67 |

1940 年のモノラルのオーケストラ録音では、拍子と音階は正解、テンポは倍の拍節レベルで正解、参照旋律の音符の 60% を
復元し（偶然なら 13%）、旋律が 4 回現れるうちの 6 通りの組み合わせすべてを繰り返し検出器が見つけました。

公開されている注釈付きデータで測った各部品の成績です（スクリプトは `eval/`）。

| 部品 | データ | 結果 |
|---|---|---|
| 楽器の有無、20 クラス | OpenMIC-2018 のテスト分割（実録音 5,085 クリップ） | 平均適合率（mAP）0.86（AudioSet のラベルだけなら 0.825） |
| 同上 | MusicNet（クラシックの録音 330 件） | ピアノ、ヴァイオリン、チェロ 0.98〜0.99、クラリネット 0.87、フルート 0.58。コントラバスは検出できない |
| 同上 | BabySlakh（合成音のレンダリング） | 0.65。合成音では管楽器が弱い |
| 歌の音高曲線 | vocadito（独唱 40 人） | raw pitch accuracy 0.98 |
| 歌の音符（オンセット 50 ms、音高 50 セント） | vocadito | F 値 0.64（人間の注釈者 2 人の一致は 0.75） |
| 分離した歌声から取った歌詞 | JamendoLyrics（実際の楽曲 79 曲、4 言語） | 単語誤り率 0.24（ドイツ語 0.13、英語 0.31） |
| スウィング、テンポ変化、強弱、アーティキュレーション、定位 | 設定が既知のレンダリング | 13 項目中 13 項目が合格 |
| 合成した歌唱（音高、言葉） | 英語のテスト曲（17 フレーズ、102 語）と中国語のテスト曲（32 文字） | 50 セント以内の音符は 94% と 95%。英語の単語誤り率は、全フレーズ第 1 テイクのままで 5%（フレーズごとに Whisper で判定） |
| 同上、日本語（VOICEVOX） | 150 BPM の曲（452 音符、22 フレーズ） | 50 セント以内の音符 94%。全行の言葉が正しく聞き取れた（文字誤り率 6%、すべて表記ゆれ） |

詳細と注意点は `skill/claude-music/references/listening-guide.md`（英語）にあります。

## 必要なもの

- 開発と動作確認は Windows 11、Python 3.12 で行っています。Linux は未検証です。任意のダウンロードのうち二つは
  Windows 用ビルドです。サンプリング音源の再生に使う sfizz（他の環境では PATH 上の `sfizz_render` を使います）と、
  VOICEVOX エンジン（127.0.0.1:50021 ですでに動いているエンジンがあれば、それをそのまま使います）です。
- 聴く側には NVIDIA の GPU を強く推奨します（3 分の音声におよそ 1 分）。固定しているビルドは PyTorch 2.8.0 と
  CUDA 12.8（RTX 50 シリーズ対応）です。CPU でも動きますが遅くなります。
- 解析モデルに約 5.5 GB（採譜、拍、タグ、分離、音高、歌詞）。音源ライブラリ（約 7 GB）、歌唱（重み 2.8 GB と
  専用の環境。PyTorch 込みで約 8 GB）、評価用データ（約 15 GB）は任意です。

## セットアップ

このリポジトリをクローンし、その中で以下を実行します。採譜モデルが古い numpy と transformers に固定されているため、
環境は二つ必要です。

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-core.txt -e . --no-deps

python -m venv .venv_models
.venv_models/Scripts/python -m pip install -r requirements-models.txt -e . --no-deps
.venv_models/Scripts/python -u setup_models.py        # バージョン固定・チェックサム検証付きで ext/ にダウンロード
```

（Linux では `Scripts/python` の代わりに `bin/python` を使います。）

音源：General MIDI の SoundFont を `ext/sounds/GeneralUser-GS.sf2` に置きます
（[GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS)、用途を問わず無料）。追加のサンプリング音源ライブラリ
（約 7 GB。ライセンスはライブラリごとに `setup/sounds_manifest.json` に記載）は次のコマンドで入ります。

```
.venv_models/Scripts/python -u setup_sounds.py
```

任意：歌唱（三つ目の環境。SoulX-Singer には他の環境と共有できないバージョン固定があります）。

```
python -m venv .venv_sing
.venv_sing/Scripts/python -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv_sing/Scripts/python -m pip install -r setup/venv_sing.txt
.venv_sing/Scripts/python -u setup/fetch_singing.py   # コード、重み、発音データ（バージョン固定・チェックサム検証付き）
```

任意：日本語の歌唱（VOICEVOX エンジン、3.0 GB、CPU で実行。展開に 7-Zip が必要）。

```
.venv/Scripts/python -u setup/fetch_voicevox.py
```

任意：楽器の有無を判定するプローブ（なければ AudioSet のラベルをそのまま対応づけます）と評価スクリプトのために、
`setup/data_manifest.json` のデータセット（約 15 GB）をダウンロードし、プローブを手元で学習します。

```
.venv_models/Scripts/python -u setup_sounds.py --manifest setup/data_manifest.json --dest ext/data
.venv_models/Scripts/python -u -m musicears.instrument_probe train
```

プローブの学習に使う音声（OpenMIC-2018、Free Music Archive 由来）は大半が非営利の Creative Commons ライセンスなので、
重みは各自のマシンで作り、配布はしません。`train --open-only` は CC BY / CC0 / パブリックドメインのクリップだけを
使います（精度は下がり、mAP 0.823）。

Claude Code にスキルをインストールします（このマシンのパスを埋め込んだうえで `~/.claude/skills/claude-music` に
コピーされます。`--dest DIR` を付けると、プロジェクトの `.claude/skills` などに入れられます）。

```
.venv/Scripts/python install_skill.py
```

## 自分の好みに合わせる

スキルの既定値（音源セット、編曲をどこまで賑やかにするか、歌声を伴奏よりどれだけ前に出すか、VOCALOID 風のサビを
どこまで高くするか、歌詞の書きぶり）は一人の聴き手の好みで、それぞれの出どころは
`skill/claude-music/references/style-profile.md` に記してあります。自分の好みは、プロジェクトのフォルダの
`musicears-style.md` か、すべてのプロジェクトに共通の `~/.musicears/style.md` に書いてください（ひな形は同じファイルに
あります）。エージェントは作曲の前にこれらを読みます。会話の中で頼んだことは、どちらよりも優先されます。

## リポジトリの構成

| パス | 内容 |
|---|---|
| `musicears/` | 聴く側（`listen`、`views`、`segment`、各モデルのラッパー）と `compose/` |
| `skill/claude-music/` | Claude Code スキル（手順書と参考ガイド） |
| `eval/` | ブラインドテストの生成と採点。繰り返し検出、演奏と音作りの計測、歌声、歌詞、楽器の有無を公開データセットで評価するスクリプト |
| `examples/` | 作例 |
| `dev/` | 開発中に使った聴き取りチェックと調査用スクリプト：歌パート（`check_singing`、`audition_takes`、`vocal_balance`）、音源ライブラリの計測、鳴りっぱなしの音の検出 |
| `tests/` | ユニットテスト（CPU のみ） |
| `setup/`、`setup_models.py`、`setup_sounds.py` | バージョンを固定したマニフェストとダウンローダー。歌唱用の環境（`venv_sing.txt`、`fetch_singing.py`、`fetch_voicevox.py`）と、MOSS-Music の評価を再実行するための環境（`venv_moss.txt`、`fetch_moss.py`） |

大きなファイルはコミットしていません。モデルの重み、音源ライブラリ、生成した音声と解析結果は、gitignore された
フォルダ（`ext/`、`work/`、`*.out/`）に置かれます。

## サードパーティのコンポーネント（ダウンロードして使い、再配布はしません）

| コンポーネント | 用途 | ライセンス |
|---|---|---|
| [Beat This!](https://github.com/CPJKU/beat_this) | 拍と小節頭 | MIT |
| [lv-chordia](https://pypi.org/project/lv-chordia/) | コード認識 | MIT |
| [YourMT3+](https://huggingface.co/mimbres/YourMT3) | 多楽器の採譜 | Hugging Face 上では Apache-2.0（作者の GitHub の記載は GPL-3.0） |
| [AST AudioSet](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) | 楽器タグ、楽器プローブ用の特徴量 | BSD-3-Clause |
| [Demucs](https://github.com/facebookresearch/demucs) htdemucs_ft、htdemucs_6s | 音源分離 | コードは MIT。Hugging Face の重みのミラーにはライセンス表示がなく、モデルは MUSDB18-HQ（研究用途）と内部データで学習されています。商用利用の場合は各自で確認してください |
| [torchcrepe](https://github.com/maxrmorrison/torchcrepe) | 歌の音高曲線 | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) と Whisper large-v3 | 歌詞 | MIT |
| [CLAP](https://huggingface.co/laion/clap-htsat-fused)（clap-htsat-fused） | 和楽器を含む、ゼロショットでの楽器名の推定 | Apache-2.0 |
| [TinySoundFont](https://pypi.org/project/tinysoundfont/) | SoundFont のレンダリング | MIT |
| [sfizz](https://sfz.tools/sfizz/) | SFZ 音源ライブラリのレンダリング | BSD-2-Clause |
| [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) のコードと重み | 歌声合成（付属の二つのプロンプト音声） | Apache-2.0 |
| [VOICEVOX ENGINE](https://github.com/VOICEVOX/voicevox_engine) と各音声 | 日本語の歌唱 | エンジンは LGPL-3.0（デュアルライセンス）。各音声はキャラクターごとの利用規約に従い、「VOICEVOX:」とキャラクター名のようなクレジット表記が求められます |
| [g2p_en](https://github.com/Kyubyong/g2p)、[NLTK](https://www.nltk.org/) と CMUdict 0.6、averaged perceptron tagger | 英語の発音 | Apache-2.0。CMUdict は利用制限なし（謝辞の記載を要請）。tagger は MIT |
| サンプリング音源ライブラリ（Virtual Playing Orchestra、Salamander Grand Piano、Karoryfer の各セット、yukishami、SCC Taiko など） | 楽器の音 | ライブラリごとに `setup/sounds_manifest.json` に記載（CC0、CC BY、CC BY-SA、自由利用の規約）。CC BY-SA の太鼓を使ったレンダリングには、同じライセンスを付ける必要が生じる場合があります |

YourMT3+ のチェックポイントは、PyTorch の weights-only アンピックラーと、クラスを明示した許可リストで読み込みます。
Demucs の重みは safetensors で、メタデータに書けるのは Demucs のクラス名だけです。CLAP
（[laion/clap-htsat-fused](https://huggingface.co/laion/clap-htsat-fused)、Apache-2.0、safetensors）は和楽器を含む
ゼロショットの順位づけを返しますが、一般的な楽器では AST より弱く（OpenMIC の mAP 0.72）、手がかりとしてのみ
使います。これは `laion/larger_clap_music` の代わりに入れたものです。そちらは公開されている重みファイルの中身が
未学習の重み（正規化層の重みがすべてちょうど 1.0）で、ローダーは今でもそのような重みを拒否します。

評価用データセット（`setup/data_manifest.json`、再配布はしません）：vocadito、BabySlakh、OpenMIC-2018、MusicNet
（CC BY 4.0。OpenMIC と MusicNet の音声は録音ごとのライセンス）、JamendoLyrics（曲ごとのライセンスで、大半が非営利。
評価にのみ使用）。

## ライセンス

Claude Music はデュアルライセンスです。

- **GNU Affero General Public License v3.0 のみ**（`AGPL-3.0-only`、[LICENSE](LICENSE) を参照）。AGPL のもとで、
  使用、研究、改変、共有ができます。配布する場合、または改変版をネットワーク越しに人に使わせる場合は、対応する
  ソースコード一式を同じライセンスで利用者に提供しなければなりません。
- **商用ライセンス**：AGPL の義務を負わずにプロプライエタリな製品やサービスで使うには、著作権者から商用ライセンスを
  取得してください（連絡先はリポジトリ所有者のプロフィールを参照）。

コントリビューションは [CONTRIBUTING.md](CONTRIBUTING.md) の条件で受け付けます。デュアルライセンスを保つための
条件です。サードパーティのモデルと音源ライブラリは Claude Music の一部ではなく、それぞれのライセンスに従います
（上の表と `setup/`）。
