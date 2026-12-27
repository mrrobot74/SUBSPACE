# SUBSPACE — Tactical Bridge Simulator & Procedural Crew Audio Drama (v4.0)

**Author / Maintainer:** `mr.robot` (`mr.robotic@googlemail.com`)

**SUBSPACE** ist ein taktischer Raumschiff-Brücken-Simulator und ein prozedurales Sci-Fi-Hörspiel für Windows (Python 3.11+, PySide6).  
Die App verbindet ein lokales LLM (`llama.cpp` via `llama-server.exe` mit NVIDIA CUDA & Vulkan/CPU), neuronale Echtzeit-Sprachsynthese (**Kokoro-82M ONNX** für DE/EN + **Piper-TTS HQ** für PL, 0 MB VRAM), lokale Spracherkennung (**faster-whisper** PTT & Hands-Free-VAD), einen mehrkanaligen Prozedural-Audio-Mixer (`pygame-ce` + `NumPy` + `SciPy`) und ein vollständig lokalisiertes (**DE / EN / PL**) Cassette-Futurism / LCARS-Brückenterminal.

> 📄 **Vollständige 5-seitige Dokumentation:** [SUBSPACE_Dokumentation.pdf](SUBSPACE_Dokumentation.pdf)

---

## Screenshots

| Taktische Brücke (DE · LCARS Cyan · Feind-Gegenfeuer & Intercom) | Nostromo Amber HUD & Silent Running Stealth (EN) |
| :---: | :---: |
| ![Tactical Bridge DE](docs/screenshots/01_bridge_tactical_combat_de.png) | ![Nostromo Amber Stealth EN](docs/screenshots/02_bridge_amber_stealth_en.png) |

| Polnische Lokalisierung & Tactical Red HUD (PL) | Pre-Flight-Konfiguration & KI-Crew-Generator |
| :---: | :---: |
| ![Polish Tactical Red HUD](docs/screenshots/03_bridge_polish_pl.png) | ![Pre-Flight Crew Setup](docs/screenshots/04_preflight_crew_setup.png) |

| FTL-Sternenkarte, Hangar & 18+ Schwarzmarkt | Kompakte 3-Tab-Settings (KI-Engine & 6 Live-Sampling-Regler) |
| :---: | :---: |
| ![FTL Star Map & Black Market](docs/screenshots/05_starmap_hangar_blackmarket.png) | ![AI Engine & Sampling Settings](docs/screenshots/06_settings_ai_engine.png) |

---

## Highlights & Features (v4.0)

- **Lokales LLM (`llama.cpp` CUDA / Vulkan) & Live-Tuning:**
  - Standard-Modell: `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf` (direkt in der App über `MODELLE` ladbar).
  - 16K Kontext (8K/16K/32K), Thinking-Modus (`OFF / HYBRID / FULL`) mit Thinking-Depth-Budget, Live-`tok/s`-Anzeige und **6 Live-KI-Sampling-Regler** (`Temperature`, `Top-P`, `Repeat Penalty`, `Repeat Last N`, `Presence Penalty`, `Frequency Penalty`) im kompakten **3-Tab-Einstellungsdialog**.
  - Automatischer **Mock-Narrative-Fallback (DE / EN / PL)**, falls kein lokaler LLM-Server läuft.
- **Kokoro-82M Native ONNX (DE & EN) + Piper-TTS HQ (PL) — 0 MB VRAM:**
  - **Deutsch:** Kokoro-82M `Victoria` (INT8) + `Martin` mit subtiler pro-Rolle-Stimmcharakteristik (`AI 1.00x`, `ENG 0.955x`, `NAV 1.045x`, `COMMS 0.975x`) für 4 klar unterscheidbare Crew-Stimmen.
  - **Englisch:** Kokoro-82M v1.0 INT8 (8 kuratierte US/UK-Stimmen).
  - **Polnisch:** 3 lokale Piper-HQ-Stimmen (`Gosia`, `Darkman`, `MC Speech`).
  - **Automatisches Sprach- & Geschlechts-Matching** sowie **Satz-für-Satz SSE-Streaming** (~1,5 s Latenz bis zum ersten gesprochenen Satz).
- **Direkter 1-zu-1 Offiziers-Intercom (`AI / ENG / NAV`, `@eng`, `@nav`, `@ai`, `@<Name>` & Crew-Klick):**
  - Privatgespräche mit jedem Offizier (oder dem Schiffscomputer) ohne Zugverbrauch — auch per Klick auf den Namen in `TAKTIK-INTEL` oder Push-to-Talk (`F2`).
  - Reagiert live auf Tonfall: Beruhigen/Loben (`-8% Stress`, `+5 Loyalität`), Verhör/Meuterei-Verdacht, Anekdoten oder 18+ Grimdark Schlagabtausch.
- **Aktiver Viewscreen-Raumkampf, Gegenfeuer & Fraktions-Konsequenzen:**
  - Klickbarer **Main Viewscreen**, Radar, Ziel-Schild/HP-Balken, Phaser, Quantentorpedos, Tarnmodus (`SILENT RUNNING`), Cyber-Breach (`HACK TARGET`), Frequenz-Tuner (`TUNE FREQ`) und EVA-Außenteams (`AWAY TEAM` + Alien-Artefakte).
  - **Aktives Feind-Gegenfeuer:** Überlebende Feinde und `RED`-Alert-Kontakte schießen mit animiertem rotem Disruptor-Strahl zurück — gemildert durch Power Routing (`SHD+` absorbiert 55 %, `ENG+` 35 % Ausweichchance, `EVASIVE` 100 % Ausweichen).
  - **Fraktions-Konsequenzen:** Hoher Ruf (`FLEET`, `SYNDICATE`, `SCIENCE` ≥ +3) löst Verbündeten-Drops aus; feindlicher Ruf (≤ -3) schickt Abfangjäger (`AEGIS`) oder Kopfgeldjäger (`VIPER`) auf das Radar.
- **8 Generative Sci-Fi-Musikstile, Stereo Space-Echo & Dynamische Brücken-Ambience:**
  - `DEEP_SPACE`, `SYNTH_PULSE`, `TENSION_DRONE`, `ORBITAL_DRIFT`, `CYBER_NOIR`, `VOID_HORROR`, `WARP_DRIVE`, `SOLAR_CHORAL` (+ `AUTO`) über 10 Tonleitern mit Stereo-Ping-Pong-Echo & Auto-Ducking.
  - Subtile Brücken-Ambience: knarzende Hülle (`hull_creak` < 40 % Hülle) & Herzschlag-Impuls (`heartbeat_pulse` ≥ 75 % Stress).
- **100 % Lokalisiert (DE / EN / PL) & 18+ Grimdark-Modus.**

---

## Installation, Start & Tests

```powershell
cd subspace
pip install -r requirements.txt
python main.py
```

Alternativ genügt ein Doppelklick auf `subspace/SUBSPACE.bat`.

> **Hinweis zu großen Binärdateien:** Die GGUF-Sprachmodelle (`subspace/models/`), Whisper-Caches, Kokoro/Piper-Stimmpakete (`subspace/voices/`) sowie `llama-server.exe` + CUDA-DLLs (`subspace/bin/`) sind bewusst per `.gitignore` ausgeschlossen. GGUF-Modelle, Whisper und alle Stimmpakete lassen sich direkt in der App über den Button **`MODELLE`** herunterladen; für den lokalen LLM-Server genügt eine aktuelle Windows-Release von [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) in `subspace/bin/` (bzw. `subspace/bin/cuda/`). Ohne Server startet SUBSPACE automatisch im dreisprachigen Offline-Mock-Modus.

### Automatisierte Test-Suite

```powershell
python subspace/tests/test_subspace_core.py
```
