"""Voice-over for a Reel with OmniVoice (the engine behind VoiceStudio), cloned from Tan's own voice.

    python scripts/narrate.py reels/<film>/narration.json

narration.json: video (silent render), music (music+sfx mix),
voice: which of Tan's reference clips to use (in reels/voice/, each with an exact .txt transcript):
    "tan2_a"   -> Reels (DEFAULT: first half of Tan's 25 Nov re-recording; he confirmed it on 26 Nov over tan2_b, tan2_ab and original)
    "tan2_b"   -> second half of the same 25 Nov recording
    "tan2_ab"  -> both halves merged (25 s; slower, not preferred)
    "original" -> Tan's first clip (Nov 2026; had a mismatched transcript, sounded off)
    "hype"    -> Reels (test alternative)
    "explain" -> carousels / slower walkthroughs
    "punchy"  -> end cards / short lines
  (or voice_ref: a path to any other reference clip),
speed (optional, default 1.0, keep 1.0-1.1), out,
lines: [{start: seconds, max: seconds the line may last, text, voice (optional, per-line override)}]
Each line is generated with a duration cap so it fits its scene, placed on the timeline,
the music is ducked under the voice, the whole mix is normalised to -14 LUFS and muxed.
"""
import functools
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omnivoice import OmniVoice

try:
    from omnivoice import VoiceClonePrompt
except ImportError:
    VoiceClonePrompt = None

print = functools.partial(print, flush=True)  # live progress in the Actions log
SR = 48000
VOICE_DIR = Path("reels/voice")
PROMPT_DIR = VOICE_DIR / "prompts"


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    work = Path("vo_work"); work.mkdir(exist_ok=True)
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", cfg["video"]]).decode().strip())
    track = np.zeros(int(dur * SR) + SR, dtype=np.float32)
    prompts = {}

    def get_prompt(voice):
        if voice in prompts:
            return prompts[voice]
        ref = Path(voice) if voice.endswith((".wav", ".mp3", ".m4a")) else VOICE_DIR / f"{voice}.wav"
        ref_txt_file = ref.with_suffix(".txt")
        ref_text = ref_txt_file.read_text().strip() if ref_txt_file.exists() else None
        cache = PROMPT_DIR / f"{ref.stem}.pt"
        prompt = None
        # reuse the saved voice prompt if it was built from this exact clip + transcript
        stamp = cache.with_suffix(".src")
        sig = hashlib.sha256(ref.read_bytes() + (ref_text or "").encode()).hexdigest()
        if cache.exists() and stamp.exists() and stamp.read_text() == sig and VoiceClonePrompt is not None:
            try:
                prompt = VoiceClonePrompt.load(str(cache))
                print(f"voice '{voice}': loaded saved prompt {cache}")
            except Exception as e:  # format changed between omnivoice versions: rebuild
                print(f"voice '{voice}': saved prompt unusable ({e}), rebuilding")
        if prompt is None:
            if ref_text is None:  # no transcript yet: transcribe once, keep it for next time
                model.load_asr_model()
            prompt = model.create_voice_clone_prompt(ref_audio=str(ref), ref_text=ref_text)
            got = getattr(prompt, "ref_text", None)
            if got and not ref_txt_file.exists():
                ref_txt_file.write_text(got)
                print("reference transcript:", got)
            try:
                PROMPT_DIR.mkdir(parents=True, exist_ok=True)
                prompt.save(str(cache))
                stamp.write_text(sig)
                print(f"voice '{voice}': built from {ref}, saved prompt {cache}")
            except Exception as e:
                print(f"voice '{voice}': built from {ref} (could not save prompt: {e})")
        prompts[voice] = prompt
        return prompt

    default_voice = cfg.get("voice") or cfg.get("voice_ref") or "tan2_a"
    speed = float(cfg.get("speed", 1.0))

    def gen(text, voice, seed=7, **kw):
        if "duration" not in kw and speed != 1.0:
            kw["speed"] = speed
        a = model.generate(text=text, voice_clone_prompt=get_prompt(voice), language="en", seed=seed, **kw)[0]
        a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        return a.squeeze().astype(np.float32)

    # speaker-similarity scoring (picks the take that sounds most like Tan's reference clip)
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        enc = VoiceEncoder("cpu")
        ref_emb = {}

        def similarity(audio, voice):
            if voice not in ref_emb:
                ref = Path(voice) if voice.endswith((".wav", ".mp3", ".m4a")) else VOICE_DIR / f"{voice}.wav"
                ref_emb[voice] = enc.embed_utterance(preprocess_wav(str(ref)))
            e = enc.embed_utterance(preprocess_wav(audio, source_sr=24000))
            return float(np.dot(e, ref_emb[voice]))
    except Exception as e:  # scoring is optional
        print("speaker scoring off:", e)

        def similarity(audio, voice):
            return 0.0

    TAKES = int(cfg.get("takes", 1))   # 3 takes x 7 lines overran the 150-min CPU limit (2 Dec 2026)
    SLACK = float(cfg.get("slack", 0.35))   # a natural take may run this many seconds past "max"

    for i, ln in enumerate(cfg["lines"]):
        voice = ln.get("voice", default_voice)
        # Natural speed first: several takes, keep the most Tan-like one that fits (no squeezing)
        takes = []
        for seed in (7, 11, 23, 42, 99)[:TAKES]:
            a = gen(ln["text"], voice, seed=seed)
            takes.append((len(a) / 24000 <= ln["max"] + SLACK, similarity(a, voice), a))
        fits = [t for t in takes if t[0]]
        if fits:
            audio = max(fits, key=lambda t: t[1])[2]
        else:  # every natural take is too long: fit it, but never squeeze below 85% of natural length
            short = min(takes, key=lambda t: len(t[2]))[2]
            target = max(ln["max"] + SLACK, 0.85 * len(short) / 24000)
            audio = gen(ln["text"], voice, duration=target)
            print(f"  line {i}: no natural take fit {ln['max']}s; fitted to {target:.2f}s (shorten this line's text next time)")
        print(f"  line {i}: similarity of takes {[round(t[1], 3) for t in takes]}")
        p = work / f"line{i}.wav"
        sf.write(p, audio, 24000)
        up = work / f"line{i}_48k.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-ar", str(SR), "-ac", "1", str(up)], check=True)
        a, _ = sf.read(up, dtype="float32")
        s = int(ln["start"] * SR)
        track[s:s + len(a)] += a[: len(track) - s]
        print(f"line {i}: {len(a)/SR:.2f}s (max {ln['max']}s) {ln['text']}")
    sf.write(work / "vo.wav", track[: int(dur * SR)], SR)
    # music ducks under the voice (sidechain), then master to -14 LUFS
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", cfg["music"], "-i", str(work / "vo.wav"),
        "-filter_complex",
        "[1:a]aformat=channel_layouts=stereo,volume=1.6,asplit=2[vo][sc];"
        "[0:a]volume=0.55[m];[m][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=300[duck];"
        "[duck][vo]amix=inputs=2:normalize=0,loudnorm=I=-14:TP=-1:LRA=11[out]",
        "-map", "[out]", "-ar", str(SR), str(work / "final_mix.wav")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", cfg["video"], "-i", str(work / "final_mix.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", cfg["out"]], check=True)
    print("->", cfg["out"])


if __name__ == "__main__":
    main(sys.argv[1])
