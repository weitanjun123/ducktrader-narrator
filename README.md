# ducktrader-narrator

Voice-over for DuckTrader4444 Reels using **Chatterbox** (Resemble AI, MIT licence) default voice on a free GitHub Actions CPU runner.

- 3 moods per line: `calm`, `normal`, `hype` (set `"mood"` on a line, or leave it out for auto). Since 30 Dec 2026.
- Old engine (Tan's OmniVoice clone) kept as `scripts/narrate_omnivoice.py` + workflow *Narrate Reel (old OmniVoice, Tan clone)*.

- Each Reel lives in `reels/<name>/` with `video_9x16.mp4` (silent), `music_mix.wav` and `narration.json`.
- Run **Actions → Narrate Reel → Run workflow** with the narration.json paths. The result is committed as `reels/<name>/final_vo.mp4`.
- (Old OmniVoice workflow only) Tan's voice reference is **not** in this repo. It is rebuilt at run time from repository secrets
  (`VOICE_TAN2_A_PART1`, `VOICE_TAN2_A_PART2`, `VOICE_TAN2_A_TEXT`) and deleted after the run.
- No tokens or keys are used.
