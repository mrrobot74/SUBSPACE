# SUBSPACE — Tactical Bridge Simulator & Procedural Crew Audio Drama (v4.0)

**Author / Maintainer:** `mr.robot` (`mr.robotic@googlemail.com`)

**SUBSPACE** ist ein taktischer Raumschiff-Brücken-Simulator und ein prozedurales Sci-Fi-Hörspiel für Windows (Python 3.11+, PySide6).  
Die App verbindet ein lokales LLM (`llama.cpp` via `llama-server.exe` mit NVIDIA CUDA & Vulkan/CPU), neuronale Echtzeit-Sprachsynthese (**Kokoro-82M ONNX** für DE/EN + **Piper-TTS HQ** für PL, 0 MB VRAM), lokale Spracherkennung (**faster-whisper** PTT & Hands-Free-VAD), einen mehrkanaligen Prozedural-Audio-Mixer (`pygame-ce` + `NumPy` + `SciPy`) und ein vollständig lokalisiertes (**DE / EN / PL**) Cassette-Futurism / LCARS-Brückenterminal.

---

## Highlights & Features (v4.0)

- **Lokales LLM (`llama.cpp` CUDA / Vulkan) & Live-Tuning:**
  - Standard-Modell: `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf` (direkt in der App über `MODELS / WHISPER...` ladbar).
  - 16K Kontext (8K/16K/32K), Thinking-Modus (`OFF / HYBRID / FULL`) mit Thinking-Depth-Budget, Live-`tok/s`-Anzeige und **6 Live-KI-Sampling-Regler** (`Temperature`, `Top-P`, `Repeat Penalty`, `Repeat Last N`, `Presence Penalty`, `Frequency Penalty`) im kompakten **3-Tab-Einstellungsdialog**.
  - Automatischer **Mock-Narrative-Fallback (DE / EN / PL)**, falls kein lokaler LLM-Server läuft.
- **Kokoro-82M Native ONNX (DE & EN) + Piper-TTS HQ (PL) — 0 MB VRAM:**
  - **Deutsch:** Kokoro-82M `Victoria` (INT8) + `Martin` mit subtiler pro-Rolle-Stimmcharakteristik (`AI 1.00x`, `ENG 0.955x`, `NAV 1.045x`, `COMMS 0.975x`) für 4 klar unterscheidbare Crew-Stimmen — kein Downgrade auf Windows OneCore.
  - **Englisch:** Kokoro-82M v1.0 INT8 (8 kuratierte US/UK-Stimmen).
  - **Polnisch:** 3 lokale Piper-HQ-Stimmen (`Gosia`, `Darkman`, `MC Speech`).
  - **Automatisches Sprach- & Geschlechts-Matching:** Wechselt automatisch zwischen DE / EN / PL passend zur gewählten Brückensprache.
  - **Satz-für-Satz Echtzeit-Streaming:** Sowohl Crew-Züge als auch private Intercom-Antworten werden satzweise über SSE direkt in die TTS-Pipeline gestreamt (~1,5 s Latenz bis zum ersten gesprochenen Satz).
- **Direkter 1-zu-1 Offiziers-Intercom (`AI / ENG / NAV` & `@eng`, `@nav`, `@ai`, `@<Name>`):**
  - Sprich privat mit jedem Offizier (oder dem Schiffscomputer) ohne einen Story-Zug zu verbrauchen.
  - Reagiert live auf Tonfall: Beruhigen/Loben (`-8% Stress`, `+5 Loyalität`), Verhör/Meuterei-Verdacht, Anekdoten oder 18+ Grimdark Schlagabtausch.
- **Aktiver Viewscreen-Raumkampf, Gegenfeuer & Fraktions-Konsequenzen:**
  - Klickbarer **Main Viewscreen**, Radar, Ziel-Schild/HP-Balken, Phaser, Quantentorpedos, Tarnmodus (`SILENT RUNNING`), Cyber-Breach (`HACK TARGET`), Frequenz-Tuner (`TUNE FREQ`) und EVA-Außenteams (`AWAY TEAM` + Alien-Artefakte).
  - **Aktives Feind-Gegenfeuer:** Überlebende Feinde und `RED`-Alert-Kontakte schießen mit animiertem rotem Disruptor-Strahl zurück — gemildert durch Power Routing (`SHD+` absorbiert 55 %, `ENG+` 35 % Ausweichchance, `EVASIVE` 100 % Ausweichen).
  - **Fraktions-Konsequenzen:** Hoher Ruf (`FLEET`, `SYNDICATE`, `SCIENCE` ≥ +3) löst Verbündeten-Drops aus; feindlicher Ruf (≤ -3) schickt Abfangjäger (`AEGIS`) oder Kopfgeldjäger (`VIPER`) auf das Radar.
- **8 Generative Sci-Fi-Musikstile, Stereo Space-Echo & Brücken-Ambience:**
  - 8 prozedurale Stile (`DEEP_SPACE`, `SYNTH_PULSE`, `TENSION_DRONE`, `ORBITAL_DRIFT`, `CYBER_NOIR`, `VOID_HORROR`, `WARP_DRIVE`, `SOLAR_CHORAL`) + `AUTO`-Modus über 10 Tonleitern mit Stereo-Ping-Pong-Echo und Auto-Ducking auf 35 %.
  - Dynamische Brücken-Ambience: knarzende Hülle (`hull_creak` unter 40 % Hülle) & Herzschlag-Impuls (`heartbeat_pulse` ab 75 % Stress).
- **100 % Lokalisiert (DE / EN / PL) & 18+ Grimdark-Modus:**
  - Sämtliche HUD-Spalten, Buttons, Dialoge, Menüs, Prompts und Whisper-STT arbeiten synchron auf Deutsch, Englisch oder Polnisch.
  - 18+ Grimdark-Modus (standardmäßig aktiv): Crew-Loyalität, Meuterei-Warnungen, Schwarzmarkt-Tech & ungefilterter Dialogton.

---

## Projektstruktur

```text
subspace/
├── main.py                      # Einstiegspunkt & App-Initialisierung
├── SUBSPACE.bat                 # Windows 1-Klick-Start
├── requirements.txt             # Python-Abhängigkeiten
├── README.md                    # Dokumentation
├── bin/                         # llama-server.exe (Vulkan/CPU) + bin/cuda/ (CUDA 12.4)
├── models/                      # *.gguf Sprachmodelle + Whisper-STT Cache
├── voices/                      # Kokoro-82M (DE/EN) & Piper-TTS (PL) ONNX-Stimmen
├── saves/                       # Auto-Save, manuelle Saves, Logbücher & PDF-Dossiers
├── audio/
│   ├── __init__.py
│   └── sound_engine.py          # 4-Kanal-Mixer, 8 Musikstile, SFX, Rollen-Pitch & 9 DSP-Profile
├── core/
│   ├── __init__.py
│   ├── config.py                # Persistenz (subspace_config.json) inkl. 6 Sampling-Parametern
│   ├── ship_state.py            # ShipState, Kampf, Gegenfeuer, Fraktionen, Crew-Moods, 18+ Grimdark
│   ├── llm_client.py            # llama-server Lifecycle, SSE-Streaming, Intercom, JSON-Salvage
│   ├── kokoro_engine.py         # Native Kokoro-82M ONNX CPU-Engine (DE/EN)
│   ├── tts_pipeline.py          # Producer-Consumer 4-Rollen-TTS mit DE/EN/PL Auto-Switch
│   ├── stt_whisper.py           # faster-whisper Push-to-Talk & Hands-Free VAD (DE/EN/PL)
│   └── hf_downloader.py         # HuggingFace GGUF-, Whisper- & Stimm-Downloader
├── ui/
│   ├── __init__.py
│   ├── bridge_window.py         # Haupt-Brückenterminal, Intercom, Kampf-Hooks & PDF-Dossier
│   ├── settings_dialog.py       # Kompakter 3-Tab-Einstellungsdialog (Audio / Spiel / KI-Engine)
│   ├── downloader_dialog.py     # GGUF-, Whisper- & Kokoro/Piper-Voice-Manager
│   ├── preflight_dialog.py      # Pre-Flight-Konfiguration, Crew-Generator & Stimm-Setup
│   ├── tactical_dialogs.py      # Sternenkarte, Signal-Tuner, Cyber-Breach, Debrief & Blackbox
│   ├── viewscreen_widget.py     # Animierter Main Viewscreen (Phaser, Torpedos, Gegenfeuer, Stealth)
│   ├── radar_widget.py          # Animiertes QPainter Radar & Voice-Oszilloskop
│   ├── schematic_widget.py      # Interaktive Schiffs- & Subsystem-Schematik
│   ├── hud_widgets.py           # 5-Akt-Missionstracker & Crew-Avatar
│   └── styles.qss               # Cassette-Futurism / LCARS QSS Theme
└── tests/
    └── test_subspace_core.py    # Persistente automatisierte Test-Suite (Audio, TTS, LLM, Kampf, UI)
```

---

## Installation, Start & Tests

```powershell
cd subspace
pip install -r requirements.txt
python main.py
```

Alternativ genügt ein Doppelklick auf `subspace/SUBSPACE.bat`.

### Automatisierte Test-Suite ausführen

```powershell
python subspace/tests/test_subspace_core.py
```

Die Test-Suite prüft modulare Dialog-Imports, alle 8 Musikstile, neue SFX & pro-Rolle-Stimmnuancierung, Kokoro DE/EN + Piper PL Auto-Switch, Feind-Gegenfeuer, alle 5 Fraktions-Events, Officer-Intercom, JSON-Salvage, SSE-Satz-Streaming sowie native Qt-UI-Lokalisierung (DE/EN/PL) — vollständig isoliert ohne bestehende Konfigurationen oder Speicherstände zu überschreiben.
