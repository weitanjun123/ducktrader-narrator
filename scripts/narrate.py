"""Voice-over for a Reel with Chatterbox (Resemble AI, MIT licence), default voice, 3 moods.

    python scripts/narrate.py reels/<film>/narration.json

Since 30 Dec 2026 this replaces Tan's OmniVoice clone (old engine kept in narrate_omnivoice.py;
set "engine": "omnivoice" in a narration.json to use it).

narration.json: video (silent render), music (music+sfx mix), out,
mood (optional default for every line: calm | normal | hype | auto; default auto),
lines: [{start: seconds, max: seconds the line may last, text, mood (optional per-line override)}]

Moods (Chatterbox exaggeration, cfg_weight):
    calm   (0.3, 0.5)  explaining how something works, risks, warnings
    normal (0.5, 0.5)  everything else
    hype   (0.8, 0.3)  the hook, big numbers, the payoff, the follow CTA
auto picks per line: first line + last line + lines with numbers/!/? hooks -> hype,
explainer/risk words -> calm, the rest -> normal.
speed (optional, default 1.15): every line is played this much faster (pitch kept);
a line still too long for its slot is sped up up to speed + 0.15. Lines are placed on the timeline,
the music is ducked under the voice, the mix is normalised to -14 LUFS and muxed.
"""
import functools
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

print = functools.partial(print, flush=True)
SR = 48000
MOODS = {"calm": (0.3, 0.5), "normal": (0.5, 0.5), "hype": (0.8, 0.3)}
CALM_WORDS = re.compile(r"\b(because|how|means|risk|risky|careful|warning|stop|loss|lose|borrow|"
                        r"explain|works|why|slowly|remember|note|rule|never|don't)\b", re.I)
HYPE_WORDS = re.compile(r"(\$|%|!|\bbig\b|\bhuge\b|\bfollow\b|\bmillion\b|\bthousand\b|\bdouble|\bsecret\b)", re.I)


def auto_mood(i, n, text):
    if i == 0 or i == n - 1:
        return "hype"
    if HYPE_WORDS.search(text) or text.strip().endswith("?"):
        return "hype"
    if CALM_WORDS.search(text):
        return "calm"
    return "normal"


def main(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    if cfg.get("engine") == "omnivoice":
        subprocess.run([sys.executable, "scripts/narrate_omnivoice.py", cfg_path], check=True)
        return
    import torch
    import torchaudio as ta
    from chatterbox.tts import ChatterboxTTS

    work = Path("vo_work"); work.mkdir(exist_ok=True)
    model = ChatterboxTTS.from_pretrained(device="cpu")
    vsr = model.sr
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", cfg["video"]]).decode().strip())
    track = np.zeros(int(dur * SR) + SR, dtype=np.float32)
    default_mood = cfg.get("mood", "auto")
    SLACK = float(cfg.get("slack", 0.35))
    SPEED = float(cfg.get("speed", 1.15))  # Tan 30 Dec 2026: natural pace too slow; atempo keeps the pitch
    lines = cfg["lines"]

    def gen(text, mood, seed):
        torch.manual_seed(seed)
        ex, cw = MOODS[mood]
        return model.generate(text, exaggeration=ex, cfg_weight=cw)

    for i, ln in enumerate(lines):
        mood = ln.get("mood", default_mood)
        if mood not in MOODS:
            mood = auto_mood(i, len(lines), ln["text"])
        limit = ln["max"] + SLACK
        best = None
        for seed in (7, 11):  # second take only if the first runs long
            w = gen(ln["text"], mood, seed)
            if best is None or w.shape[-1] < best.shape[-1]:
                best = w
            if w.shape[-1] / vsr <= limit:
                break
        raw = work / f"line{i}_raw.wav"
        ta.save(str(raw), best, vsr)
        natural = best.shape[-1] / vsr
        tempo = max(SPEED, min(SPEED + 0.15, natural / limit))
        up = work / f"line{i}_48k.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", f"atempo={tempo:.3f}",
                        "-ar", str(SR), "-ac", "1", str(up)], check=True)
        a, _ = sf.read(up, dtype="float32")
        s = int(ln["start"] * SR)
        track[s:s + len(a)] += a[: len(track) - s]
        note = f" x{tempo:.2f}"
        if natural / tempo > limit + 0.05:
            note += " (still long: shorten this line next time)"
        print(f"line {i} [{mood}]: {len(a)/SR:.2f}s (max {ln['max']}s){note} {ln['text']}")
    sf.write(work / "vo.wav", track[: int(dur * SR)], SR)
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
