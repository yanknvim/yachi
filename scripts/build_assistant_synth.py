#!/usr/bin/env python3
"""Generate a rich, diverse Japanese Assistant Full-Duplex dataset using Gemma 4 12B + FastQwen3Talker.

Three cached stages (safe to resume at any point):
  1. Generate ~260 diverse Japanese assistant dialogues via base Gemma 4 12B NF4 + gold seeds
     covering 5 Full-Duplex scenarios:
       - greeting_multi : 2-turn greetings / check-ins / polite everyday openers
       - qa_multi       : 2-turn helpful Japanese Q&A across 30+ everyday topics
       - silence_hold   : user pauses mid-utterance then continues (hold <SIL>, then reply)
       - backchannel    : long user turn -> mid-turn <BC> -> full <SPEAK> reply
       - barge_in       : user interrupts assistant mid-speech -> <STOP> -> answer new request
  2. Synthesize all unique user utterances via FastQwen3Talker across multiple speakers.
  3. Compose ~900-1,100 randomized 80 ms Full-Duplex windows (<= 14.4s) split cleanly by dialogue ID.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import pathlib
import random
import re
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

from yachi.compat import enable_low_vram_bnb_loading
from yachi.duplex import SAMPLE_RATE, TICK_MS

THINKER_MODEL = "cache/gemma-4-12B-it-nf4"
TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"

# Gold-standard seed dialogues guaranteeing core live-conversation scenarios work cleanly
GOLD_DIALOGUES: list[dict[str, Any]] = [
    # --- greeting_multi (2-turn rapid greetings & voice checks) ---
    {
        "scenario": "greeting_multi",
        "turns": [
            ("こんにちは。", "こんにちは！何かお手伝いできることはありますか？"),
            ("今日はいい天気だね。", "そうですね、気持ちよく過ごせそうですね。どこかお出かけの予定はありますか？"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("おはようございます。", "おはようございます！今日もいい一日にしましょうね。"),
            ("ちょっとまだ眠いんだよね。", "分かります、朝はゆっくり目を覚ましたいですよね。温かい飲み物でもいかがですか？"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("お疲れ様です。", "お疲れ様です！今日のお仕事はいかがでしたか？"),
            ("まあまあ忙しかったかな。", "それは大変でしたね。今日はゆっくり休んでくださいね。"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("もしもし、聞こえてますか？", "はい、はっきり聞こえていますよ！何でも話しかけてくださいね。"),
            ("よかった、じゃあ少し話そうか。", "もちろんです！どんなお話をしましょうか？"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("こんばんは、今大丈夫？", "こんばんは、いつでも大丈夫ですよ。どうされましたか？"),
            ("晩ごはん何にしようか迷ってて。", "いいですね。さっぱり系とこってり系、今日はどちらの気分ですか？"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("ねえ、自己紹介してみて。", "私は日本語の音声対話アシスタントのヤチです。会話や質問など気軽に話しかけてください。"),
            ("よろしくね。", "こちらこそ、よろしくお願いします！"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("こんにちは、調子はどう？", "こんにちは、とても好調ですよ！そちらはお元気ですか？"),
            ("元気だよ、ありがとう。", "よかったです！今日は何か予定がありますか？"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("あ、聞こえる？テストしてるんだけど。", "はい、バッチリ聞こえていますよ。音声もクリアです。"),
            ("反応早くていいね。", "ありがとうございます！そのまま普通に話しかけて大丈夫ですよ。"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("ただいま。", "おかえりなさい！今日も一日お疲れ様でした。"),
            ("すごく疲れたよ。", "お疲れ様です。まずは一息ついてリラックスしてくださいね。"),
        ],
    },
    {
        "scenario": "greeting_multi",
        "turns": [
            ("ちょっと相談してもいい？", "はい、もちろんです。どんなことでしょうか？"),
            ("週末の過ごし方を悩んでて。", "いいですね、インドアでのんびりするか、外に出かけるかどちらがいいですか？"),
        ],
    },
    # --- qa_multi ---
    {
        "scenario": "qa_multi",
        "turns": [
            ("おいしいコーヒーの淹れ方を教えて。", "お湯を九十度くらいにして、最初に少し蒸らしてからゆっくり注ぐと香りが立ちますよ。"),
            ("豆の挽き方はどれくらいがいい？", "ハンドドリップなら中細挽きくらいがバランスがよくておすすめです。"),
        ],
    },
    {
        "scenario": "qa_multi",
        "turns": [
            ("最近よく眠れなくて困ってるんだ。", "それはつらいですね。寝る一時間前にスマホを控えて、少し部屋を暗くすると効果的ですよ。"),
            ("なるほど、今夜試してみるよ。", "はい、ぜひ試してみてください。少しでもぐっすり眠れるといいですね。"),
        ],
    },
    {
        "scenario": "qa_multi",
        "turns": [
            ("簡単なパスタのレシピある？", "ニンニクとオリーブオイル、唐辛子のペペロンチーノが一番手軽で美味しいですよ。"),
            ("ベーコン入れてもいいかな？", "いいですね、旨味が増えてすごく美味しくなりますよ。"),
        ],
    },
    {
        "scenario": "qa_multi",
        "turns": [
            ("日本語の音声対話って難しいの？", "はい、相槌や割り込みをリアルタイムに処理する必要があるので、低遅延が重要なんです。"),
            ("八十ミリ秒くらいで反応するんだっけ。", "そうです、一秒間に十二回以上のペースで音声を聴きながら判断しています。"),
        ],
    },
    {
        "scenario": "qa_multi",
        "turns": [
            ("運動不足を解消したいんだけど、何から始めるといい？", "まずは一日十五分くらいのウォーキングから始めると無理なく続けられますよ。"),
            ("雨の日はどうしようか。", "雨の日は室内でストレッチや軽いスクワットをするだけでも十分効果がありますよ。"),
        ],
    },
    # --- silence_hold ---
    {
        "scenario": "silence_hold",
        "u1": "えーっと、今週末なんだけど",
        "u2": "箱根に日帰り温泉でも行こうかなと思ってるんだ。",
        "a": "いいですね、箱根ならアクセスもいいですし、温泉でゆっくりリフレッシュできそうですね。",
    },
    {
        "scenario": "silence_hold",
        "u1": "あのさ、明日の予定なんだけど",
        "u2": "午前中に買い物に行って、午後から映画を見ようかなって。",
        "a": "充実した一日になりそうですね。何の映画を見る予定ですか？",
    },
    {
        "scenario": "silence_hold",
        "u1": "ちょっと考えてたんだけど",
        "u2": "パソコンのキーボードを新しいのに買い替えようか迷ってるんだよね。",
        "a": "毎日使うものですし、打鍵感のいいキーボードにすると作業も楽しくなりますよね。",
    },
    # --- backchannel ---
    {
        "scenario": "backchannel",
        "u": "昨日すごく面白い映画を見たんだけど、映像も音楽も本当にきれいで、最後の展開にはびっくりしたよ。",
        "bc": "へー。",
        "a": "それはいいですね！どんなジャンルの映画だったんですか？",
    },
    {
        "scenario": "backchannel",
        "u": "最近ランニングを始めてね、最初は二キロでもきつかったんだけど、ようやく五キロ走れるようになったんだ。",
        "bc": "すごいですね。",
        "a": "継続されていて素晴らしいですね！走るペースも安定してきましたか？",
    },
    {
        "scenario": "backchannel",
        "u": "この前初めて自分でカレーをスパイスから作ってみたんだけど、思ったより香りがよくて美味しくできたんだよ。",
        "bc": "なるほど。",
        "a": "スパイスから手作りは本格的ですね！どんなスパイスを使ったんですか？",
    },
    # --- barge_in ---
    {
        "scenario": "barge_in",
        "u1": "京都のおすすめ観光スポットをいくつか教えて。",
        "a_long": "清水寺や金閣寺、伏見稲荷大社、嵐山の竹林の小径などが定番で、季節ごとに違う景色が楽しめますし、グルメも豊富です。",
        "u2": "あ、ごめん、静かな穴場がいいな。",
        "a2": "失礼しました。穴場でしたら大原の三千院や詩仙堂あたりが落ち着いていておすすめですよ。",
    },
    {
        "scenario": "barge_in",
        "u1": "日本の歴史について少し教えて。",
        "a_long": "日本の歴史は縄文時代から始まり、弥生時代に稲作が広まり、古墳時代には各地に大きな古墳が築かれました。",
        "u2": "ちょっと待って、戦国時代だけでいいよ。",
        "a2": "承知しました。戦国時代は織田信長や豊臣秀吉、徳川家康らが活躍した動乱の時代ですね。",
    },
    {
        "scenario": "barge_in",
        "u1": "おすすめのプログラミング言語を教えて。",
        "a_long": "用途によって変わりますが、データ分析や人工知能ならパイソン、ウェブ開発ならタイプスクリプト、高速処理ならラストが人気です。",
        "u2": "あ、初心者向けだけでいいや。",
        "a2": "なるほど、初心者の方でしたら文法がシンプルで教材も豊富なパイソンが一番おすすめですよ。",
    },
]

TOPICS = [
    "朝の挨拶と今日の予定",
    "天気と服装の相談",
    "晩ごはんのメニュー相談",
    "コーヒー・お茶・飲み物",
    "仕事の疲れとリフレッシュ",
    "週末のお出かけ・旅行",
    "映画・アニメ・ドラマ",
    "音楽・ライブ・楽器",
    "読書・おすすめの本",
    "料理・簡単な自炊レシピ",
    "睡眠・健康・ストレッチ",
    "散歩・ランニング・運動",
    "パソコン・ガジェット選び",
    "プログラミング・AI技術",
    "部屋の片付け・整理整頓",
    "買い物・プレゼント選び",
    "カフェ・スイーツ・パン",
    "ペット・動物の話",
    "季節のイベント・花見・紅葉",
    "英語や語学の勉強",
    "時間管理・集中力のコツ",
    "温泉・銭湯・サウナ",
    "写真・カメラの趣味",
    "ゲーム・ボードゲーム",
    "電車・通勤・リモートワーク",
    "ラーメン・寿司・和食",
    "引っ越し・インテリア",
    "スマホの便利な使い方",
    "音声テスト・マイク確認の会話",
    "日常のちょっとした雑談と感謝",
]

GEN_PROMPTS = {
    "greeting_multi": (
        "テーマ「{topic}」について、ユーザーと日本語音声アシスタント（丁寧で親しみやすい口調）の短い2往復会話を3組作成してください。\n"
        "条件: 音声で読み上げて自然な話し言葉（1発話10〜35文字、記号や括弧や絵文字は禁止、漢字とひらがなと句読点のみ）。\n"
        "必ず次のJSON配列だけを出力してください:\n"
        '[{{"turns": [["ユーザー1", "アシスタント1"], ["ユーザー2", "アシスタント2"]]}}]'
    ),
    "qa_multi": (
        "テーマ「{topic}」について、ユーザーの質問・相談に日本語音声アシスタントが的確に答える2往復会話を3組作成してください。\n"
        "条件: 話し言葉、1発話12〜40文字、記号・括弧・箇条書き・絵文字は禁止。\n"
        "必ず次のJSON配列だけを出力してください:\n"
        '[{{"turns": [["ユーザー質問1", "アシスタント回答1"], ["ユーザー追質問2", "アシスタント回答2"]]}}]'
    ),
    "silence_hold": (
        "テーマ「{topic}」について、ユーザーが途中で少し言い淀んでから続きを話し、その後にアシスタントが答える会話を2組作成してください。\n"
        "条件: u1は前半（8〜18文字、文の途中）、u2は後半（12〜28文字、完結）、aはアシスタントの自然な返答（15〜38文字）。記号・括弧禁止。\n"
        "必ず次のJSON配列だけを出力してください:\n"
        '[{{"u1": "前半", "u2": "後半", "a": "返答"}}]'
    ),
    "backchannel": (
        "テーマ「{topic}」について、ユーザーが少し長めに話し（30〜50文字）、途中でアシスタントが短い相槌（bc: 2〜6文字）を打ち、話し終わった後に本応答（a: 15〜38文字）をする会話を2組作成してください。\n"
        "条件: 話し言葉、記号・括弧・絵文字禁止。\n"
        "必ず次のJSON配列だけを出力してください:\n"
        '[{{"u": "ユーザー長話", "bc": "相槌", "a": "本応答"}}]'
    ),
    "barge_in": (
        "テーマ「{topic}」について、ユーザーが質問(u1)→アシスタントが長めに説明開始(a_long: 40〜65文字)→ユーザーが途中で割り込んで軌道修正(u2: 10〜24文字)→アシスタントがすぐ切り替えて答える(a2: 18〜40文字)会話を2組作成してください。\n"
        "条件: 話し言葉、記号・括弧・絵文字禁止。\n"
        "必ず次のJSON配列だけを出力してください:\n"
        '[{{"u1": "質問", "a_long": "長い説明", "u2": "割り込み", "a2": "切り替え回答"}}]'
    ),
}

_CLEAN_RE = re.compile(r"[「」『』（）()\[\]【】*#`\"'・\n\r\t]")


def _clean_utterance(s: str) -> str:
    s = _CLEAN_RE.sub("", str(s)).strip()
    s = re.sub(r"\s+", "", s)
    return s


def _extract_json_array(raw: str) -> list[dict[str, Any]]:
    # Strip any Gemma thought block if present
    if "<|thought|>" in raw:
        raw = raw.split("<|thought|>")[-1]
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        arr = json.loads(raw[start : end + 1])
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def _validate_item(scenario: str, obj: dict[str, Any]) -> dict[str, Any] | None:
    if scenario in ("greeting_multi", "qa_multi"):
        turns = obj.get("turns")
        if not isinstance(turns, list) or len(turns) < 2:
            return None
        cleaned: list[list[str]] = []
        for pair in turns[:2]:
            if not isinstance(pair, list) or len(pair) != 2:
                return None
            u, a = _clean_utterance(pair[0]), _clean_utterance(pair[1])
            if not (2 <= len(u) <= 55 and 3 <= len(a) <= 65):
                return None
            cleaned.append([u, a])
        return {"scenario": scenario, "turns": cleaned}

    if scenario == "silence_hold":
        u1 = _clean_utterance(obj.get("u1", ""))
        u2 = _clean_utterance(obj.get("u2", ""))
        a = _clean_utterance(obj.get("a", ""))
        if not (4 <= len(u1) <= 30 and 5 <= len(u2) <= 45 and 6 <= len(a) <= 65):
            return None
        return {"scenario": scenario, "u1": u1, "u2": u2, "a": a}

    if scenario == "backchannel":
        u = _clean_utterance(obj.get("u", ""))
        bc = _clean_utterance(obj.get("bc", ""))
        a = _clean_utterance(obj.get("a", ""))
        if not (18 <= len(u) <= 70 and 1 <= len(bc) <= 10 and 6 <= len(a) <= 65):
            return None
        return {"scenario": scenario, "u": u, "bc": bc, "a": a}

    if scenario == "barge_in":
        u1 = _clean_utterance(obj.get("u1", ""))
        a_long = _clean_utterance(obj.get("a_long", ""))
        u2 = _clean_utterance(obj.get("u2", ""))
        a2 = _clean_utterance(obj.get("a2", ""))
        if not (5 <= len(u1) <= 45 and 20 <= len(a_long) <= 90 and 5 <= len(u2) <= 40 and 8 <= len(a2) <= 65):
            return None
        return {"scenario": scenario, "u1": u1, "a_long": a_long, "u2": u2, "a2": a2}

    return None


def stage1_generate_dialogues(out_path: pathlib.Path, *, target_count: int = 240) -> list[dict[str, Any]]:
    if out_path.exists():
        items = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(items) >= target_count:
            print(f"[synth] Loaded {len(items)} cached dialogues from {out_path}")
            return items

    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    print(f"[synth] Stage 1: Generating ~{target_count} diverse Japanese assistant dialogues via {THINKER_MODEL}...")
    enable_low_vram_bnb_loading()
    torch.cuda.set_device(0)
    tok = AutoTokenizer.from_pretrained(THINKER_MODEL)
    model = AutoModelForMultimodalLM.from_pretrained(
        THINKER_MODEL,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    model.eval()

    dialogues: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def _add(item: dict[str, Any]) -> bool:
        key = json.dumps(item, ensure_ascii=False, sort_keys=True)
        if key in seen_keys:
            return False
        seen_keys.add(key)
        item["dialogue_id"] = f"asst_{len(dialogues):04d}"
        dialogues.append(item)
        return True

    for g in GOLD_DIALOGUES:
        _add(dict(g))

    plan: list[tuple[str, str]] = []
    for idx, topic in enumerate(TOPICS):
        plan.append(("qa_multi", topic))
        if idx % 2 == 0:
            plan.append(("greeting_multi", topic))
        if idx % 2 == 1:
            plan.append(("backchannel", topic))
        if idx % 3 == 0:
            plan.append(("silence_hold", topic))
        if idx % 3 == 1:
            plan.append(("barge_in", topic))

    for pi, (scenario, topic) in enumerate(plan, 1):
        if len(dialogues) >= target_count:
            break
        prompt_text = GEN_PROMPTS[scenario].format(topic=topic)
        msgs = [{"role": "user", "content": prompt_text}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out_ids = model.generate(
                **inp,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                repetition_penalty=1.08,
            )
        gen = tok.decode(out_ids[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
        arr = _extract_json_array(gen)
        added = 0
        for obj in arr:
            if isinstance(obj, dict):
                valid = _validate_item(scenario, obj)
                if valid is not None and _add(valid):
                    added += 1
        print(f"  [{pi:2d}/{len(plan)}] {scenario:14s} | {topic:18s} -> +{added} (total={len(dialogues)})", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in dialogues:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    del model
    torch.cuda.empty_cache()
    print(f"[synth] Stage 1 complete: saved {len(dialogues)} dialogues to {out_path}")
    return dialogues


def _collect_user_texts(dialogues: list[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    for d in dialogues:
        sc = d["scenario"]
        if sc in ("greeting_multi", "qa_multi"):
            for u, _ in d["turns"]:
                texts.append(u)
        elif sc == "silence_hold":
            texts.extend([d["u1"], d["u2"]])
        elif sc == "backchannel":
            texts.append(d["u"])
        elif sc == "barge_in":
            texts.extend([d["u1"], d["u2"]])
    return list(dict.fromkeys(texts))


def stage2_synthesize_clips(
    dialogues: list[dict[str, Any]],
    clip_dir: pathlib.Path,
) -> dict[str, pathlib.Path]:
    clip_dir.mkdir(parents=True, exist_ok=True)
    unique_texts = _collect_user_texts(dialogues)
    index_path = clip_dir / "clip_index.json"
    clip_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}

    missing = [t for t in unique_texts if t not in clip_map or not (clip_dir / clip_map[t]).exists()]
    print(f"[synth] Stage 2: {len(unique_texts)} unique user utterances ({len(missing)} to synthesize)")

    if missing:
        from yachi.talker import FastQwen3Talker

        torch.cuda.set_device(0)
        talker = FastQwen3Talker(
            model_id=TTS_MODEL_ID,
            device="cuda:0",
            dtype=torch.bfloat16,
            compile_code_predictor=True,
            compile_vocoder=False,  # synthesize_utterance uses batch chunked_decode
            compile_talker_backbone=True,
        )
        avail_spks = sorted(talker.talker_config.spk_id.keys())
        # Prefer diverse natural speakers (exclude nothing valid)
        preferred = [s for s in ["ono_anna", "ryan", "serena", "vivian", "sohee", "eric", "aiden", "dylan"] if s in avail_spks]
        speakers = preferred or avail_spks
        print(f"  Using speakers: {speakers}", flush=True)

        # Warmup CodePredictor once
        talker.synthesize_utterance("テストです。", speaker=speakers[0], language="japanese")

        for i, text in enumerate(missing, 1):
            spk = speakers[(len(clip_map) + i) % len(speakers)]
            fname = f"u_{abs(hash(text)) % 10_000_000:07d}_{spk}.wav"
            wav_path = clip_dir / fname
            wav, sr = talker.synthesize_utterance(text=text, language="japanese", speaker=spk, max_frames=160)
            if sr != SAMPLE_RATE:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
            wav, _ = librosa.effects.trim(wav, top_db=30)
            # Peak-normalize to realistic speech level (rms ~0.06)
            rms = float(np.sqrt(np.mean(wav**2))) if len(wav) > 0 else 0.0
            if rms > 1e-4:
                wav = np.clip(wav * (0.06 / rms), -0.95, 0.95)
            sf.write(wav_path, wav.astype(np.float32), SAMPLE_RATE)
            clip_map[text] = fname
            if i % 25 == 0 or i == len(missing):
                index_path.write_text(json.dumps(clip_map, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  [{i:3d}/{len(missing)}] synthesized (last={len(wav)/SAMPLE_RATE:.2f}s, {spk}): {text[:24]}", flush=True)

        del talker
        torch.cuda.empty_cache()

    return {t: clip_dir / fn for t, fn in clip_map.items() if (clip_dir / fn).exists()}


def _silence(ms: float) -> np.ndarray:
    return np.zeros(max(0, int(round(ms * SAMPLE_RATE / 1000.0))), dtype=np.float32)


def _add_noise_and_gain(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gain = float(rng.uniform(0.55, 1.45))
    noise_std = float(rng.uniform(0.0003, 0.0020))
    out = wav * gain + rng.normal(0.0, noise_std, size=wav.shape).astype(np.float32)
    return np.clip(out, -0.98, 0.98)


def _compose_window(
    item: dict[str, Any],
    clip_cache: dict[str, np.ndarray],
    rng: np.random.Generator,
    max_ms: float = 14_400.0,
) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
    sc = item["scenario"]
    lead_ms = float(rng.choice([240.0, 320.0, 480.0, 640.0]))
    tail_ms = float(rng.choice([480.0, 640.0, 800.0]))

    if sc in ("greeting_multi", "qa_multi"):
        segs: list[np.ndarray] = [_silence(lead_ms)]
        events: list[dict[str, Any]] = []
        cur_ms = lead_ms
        for idx, (u_txt, a_txt) in enumerate(item["turns"]):
            u_wav = clip_cache.get(u_txt)
            if u_wav is None or len(u_wav) < 1600:
                return None
            u_ms = len(u_wav) * 1000.0 / SAMPLE_RATE
            resp_delay = float(rng.choice([160.0, 240.0, 320.0]))
            a_start = cur_ms + u_ms + resp_delay
            # Estimated speaking duration of assistant reply before user's next turn
            a_dur = max(1200.0, len(a_txt) * 115.0)
            if a_start + 800.0 > max_ms:
                break
            segs.append(u_wav)
            gap_after_u = resp_delay + a_dur + (float(rng.choice([240.0, 400.0])) if idx == 0 else tail_ms)
            segs.append(_silence(gap_after_u))
            events.append({"type": "speak", "start_ms": round(a_start, 1), "end_ms": round(a_start + a_dur, 1), "text": a_txt})
            cur_ms = cur_ms + u_ms + gap_after_u
        if not events:
            return None
        wav = np.concatenate(segs)
        max_samples = int(round(max_ms * SAMPLE_RATE / 1000.0))
        wav = wav[:max_samples]
        return _add_noise_and_gain(wav, rng), events

    if sc == "silence_hold":
        w1 = clip_cache.get(item["u1"])
        w2 = clip_cache.get(item["u2"])
        if w1 is None or w2 is None:
            return None
        mid_pause = float(rng.choice([320.0, 400.0, 480.0, 560.0]))
        resp_delay = float(rng.choice([240.0, 320.0]))
        a_txt = item["a"]
        a_dur = max(1200.0, len(a_txt) * 115.0)
        u_end = lead_ms + (len(w1) + len(w2)) * 1000.0 / SAMPLE_RATE + mid_pause
        a_start = u_end + resp_delay
        if a_start + 800.0 > max_ms:
            return None
        wav = np.concatenate([_silence(lead_ms), w1, _silence(mid_pause), w2, _silence(resp_delay + a_dur + tail_ms)])
        wav = wav[: int(round(max_ms * SAMPLE_RATE / 1000.0))]
        events = [{"type": "speak", "start_ms": round(a_start, 1), "end_ms": round(a_start + a_dur, 1), "text": a_txt}]
        return _add_noise_and_gain(wav, rng), events

    if sc == "backchannel":
        w = clip_cache.get(item["u"])
        if w is None:
            return None
        u_ms = len(w) * 1000.0 / SAMPLE_RATE
        bc_start = round((lead_ms + u_ms * float(rng.uniform(0.45, 0.62))) / TICK_MS) * TICK_MS
        resp_delay = float(rng.choice([160.0, 240.0, 320.0]))
        a_start = lead_ms + u_ms + resp_delay
        a_txt = item["a"]
        a_dur = max(1200.0, len(a_txt) * 115.0)
        if a_start + 800.0 > max_ms:
            return None
        wav = np.concatenate([_silence(lead_ms), w, _silence(resp_delay + a_dur + tail_ms)])
        wav = wav[: int(round(max_ms * SAMPLE_RATE / 1000.0))]
        events = [
            {"type": "bc", "start_ms": round(bc_start, 1), "end_ms": round(bc_start + 480.0, 1), "text": item["bc"]},
            {"type": "speak", "start_ms": round(a_start, 1), "end_ms": round(a_start + a_dur, 1), "text": a_txt},
        ]
        return _add_noise_and_gain(wav, rng), events

    if sc == "barge_in":
        w1 = clip_cache.get(item["u1"])
        w2 = clip_cache.get(item["u2"])
        if w1 is None or w2 is None:
            return None
        w1_ms = len(w1) * 1000.0 / SAMPLE_RATE
        w2_ms = len(w2) * 1000.0 / SAMPLE_RATE
        resp_delay = float(rng.choice([160.0, 240.0]))
        a1_start = lead_ms + w1_ms + resp_delay
        # Barge in after 400..800 ms (5..10 dense tokens into a_long!)
        speak_before_int = float(rng.choice([400.0, 480.0, 560.0, 640.0, 720.0]))
        u2_start = a1_start + speak_before_int
        stop_lat = float(rng.choice([160.0, 240.0]))
        a1_stop = u2_start + stop_lat
        a2_start = u2_start + w2_ms + float(rng.choice([160.0, 240.0]))
        a2_txt = item["a2"]
        a2_dur = max(1200.0, len(a2_txt) * 115.0)
        if a2_start + 800.0 > max_ms:
            return None
        wav = np.concatenate([
            _silence(lead_ms),
            w1,
            _silence(resp_delay + speak_before_int),
            w2,
            _silence((a2_start - (u2_start + w2_ms)) + a2_dur + tail_ms),
        ])
        wav = wav[: int(round(max_ms * SAMPLE_RATE / 1000.0))]
        events = [
            {
                "type": "speak",
                "start_ms": round(a1_start, 1),
                "end_ms": round(a1_start + len(item["a_long"]) * 115.0, 1),
                "stop_ms": round(a1_stop, 1),
                "text": item["a_long"],
            },
            {
                "type": "speak",
                "start_ms": round(a2_start, 1),
                "end_ms": round(a2_start + a2_dur, 1),
                "text": a2_txt,
            },
        ]
        return _add_noise_and_gain(wav, rng), events

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build diverse Japanese Assistant Full-Duplex synthetic corpus")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("data/assistant_synth_ja"))
    parser.add_argument("--target-dialogues", type=int, default=220)
    parser.add_argument("--variants-per-dialogue", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dialogues = stage1_generate_dialogues(args.out_dir / "dialogues.jsonl", target_count=args.target_dialogues)
    clip_paths = stage2_synthesize_clips(dialogues, args.out_dir / "clips")

    # Preload clips into RAM (~30 MB total)
    clip_cache: dict[str, np.ndarray] = {}
    for txt, p in clip_paths.items():
        w, _ = sf.read(p, dtype="float32")
        clip_cache[txt] = w

    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Split cleanly by dialogue_id
    dids = [d["dialogue_id"] for d in dialogues]
    py_rng.shuffle(dids)
    n_val = max(10, int(round(len(dids) * args.val_ratio)))
    val_ids = set(dids[:n_val])

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []

    for d in dialogues:
        did = d["dialogue_id"]
        is_val = did in val_ids
        n_var = 2 if is_val else args.variants_per_dialogue
        for v in range(n_var):
            res = _compose_window(d, clip_cache, rng)
            if res is None:
                continue
            wav, events = res
            sid = f"{did}_v{v:02d}"
            rel_wav = pathlib.Path("wavs") / f"{sid}.wav"
            sf.write(args.out_dir / rel_wav, wav, SAMPLE_RATE)
            rec = {
                "id": sid,
                "conv_id": did,
                "source": "assistant_synth",
                "scenario": d["scenario"],
                "user_audio_path": str(rel_wav),
                "duration_ms": round(len(wav) * 1000.0 / SAMPLE_RATE, 1),
                "events": events,
            }
            if is_val:
                val_recs.append(rec)
            else:
                train_recs.append(rec)

    py_rng.shuffle(train_recs)
    for split, recs in [("train", train_recs), ("val", val_recs)]:
        p = args.out_dir / f"{split}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sc_counts = Counter(r["scenario"] for r in train_recs)
    print(f"\n=== Assistant Synthetic Corpus Ready: {args.out_dir} ===")
    print(f"Train windows: {len(train_recs)} | Val windows: {len(val_recs)}")
    print(f"Train scenarios: {dict(sc_counts)}")


if __name__ == "__main__":
    main()
