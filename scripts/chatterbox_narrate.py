"""Voice-over with Chatterbox's default voice (no clone), 3 moods: calm / normal / hype.
    python scripts/chatterbox_narrate.py reels/<film>/chatterbox.json
json: music, out (audio, .m4a), speed (default 1.15, pitch kept), lines: [{start, max, mood, text}]
A take longer than "max" is sped up a bit more (never past 1.35x); the log flags it."""
import json, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio as ta
from chatterbox.tts import ChatterboxTTS

MOODS = {"calm": (0.3, 0.5), "normal": (0.5, 0.5), "hype": (0.8, 0.3)}  # exaggeration, cfg_weight
cfg = json.loads(Path(sys.argv[1]).read_text())
work = Path("vo_work"); work.mkdir(exist_ok=True)
model = ChatterboxTTS.from_pretrained(device="cpu")
lines, SR = cfg["lines"], 48000
auto = "start" not in lines[0]  # no start times: place lines one after another, "gap" seconds apart
track = np.zeros(int(60 * SR), dtype=np.float32)
cursor, timing = 0.1, []
for i, ln in enumerate(lines):
    torch.manual_seed(7 + i)
    ex, cw = MOODS[ln["mood"]]
    wav = model.generate(ln["text"], exaggeration=ex, cfg_weight=cw)
    raw, fit = work / f"raw{i}.wav", work / f"fit{i}.wav"
    ta.save(str(raw), wav, model.sr)
    trim = "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", trim, str(fit)], check=True)
    n = sf.info(str(fit)).duration
    tempo = min(1.35, max(float(cfg.get("speed", 1.15)), n / ln["max"]))
    out = work / f"line{i}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(fit), "-af", f"atempo={tempo:.3f}", "-ar", str(SR), "-ac", "1", str(out)], check=True)
    a, _ = sf.read(out, dtype="float32")
    flag = "  TOO LONG" if len(a) / SR > ln["max"] + 0.15 else ""
    print(f"line {i} [{ln['mood']}]: {len(a)/SR:.2f}s (max {ln['max']}s, tempo {tempo:.2f}){flag} {ln['text']}", flush=True)
    st = cursor if auto else ln["start"]
    timing.append([round(st, 2), round(st + len(a) / SR, 2)])
    cursor = st + len(a) / SR + float(cfg.get("gap", 0.3))
    s = int(st * SR)
    track[s:s + len(a)] += a[: len(track) - s]
track = track[: int((max(e for _, e in timing) + 0.2) * SR)]
sf.write(work / "vo.wav", track, SR)
if "timing" in cfg:
    Path(cfg["timing"]).write_text(json.dumps(timing))
if "music" in cfg:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", cfg["music"], "-i", str(work / "vo.wav"), "-filter_complex",
        "[1:a]aformat=channel_layouts=stereo,volume=1.6,asplit=2[vo][sc];[0:a]aformat=channel_layouts=stereo,volume=0.55[m];"
        "[m][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=300[duck];"
        "[duck][vo]amix=inputs=2:normalize=0,loudnorm=I=-14:TP=-1:LRA=11[out]",
        "-map", "[out]", "-ar", str(SR), "-c:a", "aac", "-b:a", "192k", cfg["out"]], check=True)
else:  # voice only, mixed with music elsewhere
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "vo.wav"), "-c:a", "aac", "-b:a", "192k", cfg["out"]], check=True)
# read the voice back so wrong words show up in the log
from faster_whisper import WhisperModel
segs, _ = WhisperModel("base.en", compute_type="int8").transcribe(str(work / "vo.wav"))
for s in segs:
    print(f"heard {s.start:5.1f}-{s.end:5.1f} {s.text}")
