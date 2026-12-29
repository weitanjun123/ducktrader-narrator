"""Chatterbox default-voice samples (no voice clone). Free, MIT licence."""
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

LINE = ("In 2021, a guy paid four hundred thousand dollars for one Charizard card. "
        "Here's what happened next.")
SETTINGS = {  # name: (exaggeration, cfg_weight)
    "1_calm": (0.3, 0.5),
    "2_normal": (0.5, 0.5),
    "3_hype": (0.8, 0.3),
}
model = ChatterboxTTS.from_pretrained(device="cpu")
for name, (ex, cfg) in SETTINGS.items():
    wav = model.generate(LINE, exaggeration=ex, cfg_weight=cfg)
    ta.save(f"samples/chatterbox_default_{name}.wav", wav, model.sr)
    print("made", name)
