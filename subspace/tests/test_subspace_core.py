"""
SUBSPACE — Persistent Automated Core, Audio, TTS, LLM & UI Test Suite.

Run directly:
    python subspace/tests/test_subspace_core.py
Or via unittest:
    python -m unittest discover -s subspace/tests -p "test_*.py"

Safety guarantees:
- Never modifies real `subspace/subspace_config.json` or `subspace/saves/`.
- Never connects to or shuts down any externally running `llama-server.exe`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

# Ensure `subspace/` is on sys.path whether run from repo root or `subspace/`
SUBSPACE_DIR = Path(__file__).resolve().parent.parent
if str(SUBSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(SUBSPACE_DIR))

from audio.sound_engine import MUSIC_STYLES, SoundEngine
from core.config import ConfigManager, DEFAULT_CONFIG
from core.hf_downloader import RECOMMENDED_GGUF_MODELS
from core.kokoro_engine import KokoroNativeEngine
from core.llm_client import LLMClient, _clean_spoken_answer, _extract_json_object
from core.ship_state import ShipState
from core.tts_pipeline import TTSPipeline


def _make_state(ship_name: str, ship_class_id: str, sector_id: str, language: str = "DE") -> ShipState:
    return ShipState.from_preflight(
        ship_class_id=ship_class_id,
        sector_id=sector_id,
        language=language,  # type: ignore[arg-type]
        ship_name=ship_name,
    )


class TestModularImportsAndDefaults(unittest.TestCase):
    """Verify modular UI dialog split and v4.0 defaults."""

    def test_dialog_module_imports_and_reexports(self) -> None:
        from ui import bridge_window
        from ui.downloader_dialog import HFDownloaderDialog, _ActivateLLMWorker
        from ui.preflight_dialog import PreFlightDialog, VoiceConfigDialog
        from ui.settings_dialog import AudioSettingsDialog

        self.assertIs(bridge_window.AudioSettingsDialog, AudioSettingsDialog)
        self.assertIs(bridge_window.HFDownloaderDialog, HFDownloaderDialog)
        self.assertIs(bridge_window.PreFlightDialog, PreFlightDialog)
        self.assertIs(bridge_window.VoiceConfigDialog, VoiceConfigDialog)
        self.assertIs(bridge_window._ActivateLLMWorker, _ActivateLLMWorker)

    def test_default_model_and_sampling_defaults(self) -> None:
        expected = "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf"
        self.assertEqual(DEFAULT_CONFIG["llm"]["model_path"], expected)
        self.assertEqual(RECOMMENDED_GGUF_MODELS[0].filename, expected)
        for key in (
            "temperature",
            "top_p",
            "repeat_penalty",
            "repeat_last_n",
            "presence_penalty",
            "frequency_penalty",
        ):
            self.assertIn(key, DEFAULT_CONFIG["llm"])


class TestAudioEngineAndDSP(unittest.TestCase):
    """Verify all 8 music styles, 4 new procedural SFX, and per-role pitch nuance."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.engine = SoundEngine(base_dir=Path(cls._tmpdir.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.engine.shutdown()
        cls._tmpdir.cleanup()

    def test_all_eight_music_styles_generate_clean_buffers(self) -> None:
        from audio.sound_engine import _to_stereo_int16

        concrete_styles = [s for s in MUSIC_STYLES if s != "AUTO"]
        self.assertEqual(len(concrete_styles), 8)
        for idx, style in enumerate(concrete_styles):
            buf = self.engine._synth_ambient_music(seed=101 + idx, duration=2.0, style=style)
            self.assertEqual(buf.dtype, np.float32, f"Style {style} wrong dtype")
            self.assertEqual(buf.ndim, 2, f"Style {style} must be stereo")
            self.assertEqual(buf.shape[1], 2)
            self.assertTrue(np.all(np.isfinite(buf)), f"Style {style} produced NaN/Inf")
            pcm16 = _to_stereo_int16(buf)
            self.assertEqual(pcm16.dtype, np.int16)
            rms = float(np.sqrt(np.mean(pcm16.astype(np.float64) ** 2)))
            self.assertGreater(rms, 50.0, f"Style {style} is unexpectedly silent")

    def test_new_sfx_present_in_cache(self) -> None:
        for sfx_name in ("enemy_fire", "hull_creak", "heartbeat_pulse", "faction_chime"):
            self.assertIn(sfx_name, self.engine._sfx_cache, f"Missing SFX: {sfx_name}")

    def test_per_role_vocal_pitch_nuance_distinguishes_four_roles(self) -> None:
        # Synthesize a short 440 Hz sine wave float32 mono sample
        sr = 24000
        t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
        wave = (np.sin(2.0 * np.pi * 440.0 * t) * 0.6).astype(np.float32)

        # Using identical DSP profile ("BRIDGE_DIRECT") isolates the per-role vocal pitch nuance:
        # ENGINEERING (0.955x) > COMMS (0.975x) > AI (1.00x) > NAV (1.045x)
        lengths: dict[str, int] = {}
        for role in ("AI", "ENGINEERING", "NAV", "COMMS"):
            out = self.engine.apply_speaker_dsp(wave, sr, speaker=role, dsp_profile="BRIDGE_DIRECT")
            self.assertEqual(out.ndim, 2)
            self.assertEqual(out.shape[1], 2)
            lengths[role] = int(out.shape[0])
            self.assertGreater(lengths[role], 1000)

        self.assertGreater(lengths["ENGINEERING"], lengths["COMMS"])
        self.assertGreater(lengths["COMMS"], lengths["AI"])
        self.assertGreater(lengths["AI"], lengths["NAV"])

        # And under default "AUTO" DSP, all 4 roles remain distinct
        auto_lengths = {
            role: int(self.engine.apply_speaker_dsp(wave, sr, speaker=role, dsp_profile="AUTO").shape[0])
            for role in ("AI", "ENGINEERING", "NAV", "COMMS")
        }
        self.assertEqual(len(set(auto_lengths.values())), 4)


class TestTTSKokoroAndAutoSwitch(unittest.TestCase):
    """Verify Kokoro-82M DE/EN + Piper PL detection & automatic language switching."""

    def test_kokoro_and_piper_autoswitch_de_en_pl(self) -> None:
        kokoro = KokoroNativeEngine(voices_dir=SUBSPACE_DIR / "voices")
        descs = kokoro.list_descriptors()
        de_voices = [v for v in descs if v.lang == "DE"]
        en_voices = [v for v in descs if v.lang == "EN"]
        self.assertGreaterEqual(len(de_voices), 2, "Expected DE Victoria + Martin Kokoro packs")
        self.assertGreaterEqual(len(en_voices), 8, "Expected EN v1.0 Kokoro 8-voice pack")

        with tempfile.TemporaryDirectory() as tmp:
            eng = SoundEngine(base_dir=Path(tmp))
            try:
                tts = TTSPipeline(sound_engine=eng, base_dir=SUBSPACE_DIR)
                # DE must resolve to Kokoro DE (never OneCore/SAPI5)
                de_ai = tts.backend._resolve_voice_for_language("kokoro:af_sky", "DE", "AI")
                self.assertTrue(
                    de_ai.startswith("kokoro:de_"),
                    f"Expected kokoro:de_* for DE, got {de_ai}",
                )

                # EN must resolve to Kokoro EN
                en_eng = tts.backend._resolve_voice_for_language("kokoro:de_martin", "EN", "ENGINEERING")
                self.assertTrue(
                    en_eng.startswith("kokoro:") and not en_eng.startswith("kokoro:de_"),
                    f"Expected kokoro EN voice for EN, got {en_eng}",
                )

                # PL must resolve to local Piper PL voice
                pl_nav = tts.backend._resolve_voice_for_language("kokoro:de_victoria", "PL", "NAV")
                self.assertTrue(
                    pl_nav.startswith("piper:") and "pl_PL" in pl_nav,
                    f"Expected local Piper PL voice, got {pl_nav}",
                )
            finally:
                eng.shutdown()


class TestShipStateCombatFactionsIntercom(unittest.TestCase):
    """Verify Enemy Return Fire, Faction Consequences, and 1-on-1 Officer Intercom reactions."""

    def test_enemy_return_fire_evasive_shields_stealth(self) -> None:
        st = _make_state("ISS TEST", "horizon", "kepler_nebula", language="DE")
        st.radar_contacts = [
            {
                "kind": "SHIP",
                "dist": 0.45,
                "deg": 120.0,
                "label": "Raider Alpha",
                "hostile": True,
                "hp": 40,
                "max_hp": 40,
                "shield": 15,
                "max_shield": 15,
            }
        ]
        st.alert_level = "RED"

        # 1. Stealth blocks unprovoked return fire
        st.silent_running = True
        self.assertIsNone(st.process_enemy_return_fire(provoked_target=""))
        st.silent_running = False

        # 2. EVASIVE buff dodges 100% and consumes buff
        st.evasive_shield_active = True
        res_ev = st.process_enemy_return_fire(provoked_target="Raider Alpha")
        self.assertIsNotNone(res_ev)
        self.assertTrue(res_ev["dodged"])
        self.assertFalse(res_ev["hit"])
        self.assertFalse(st.evasive_shield_active)

        # 3. SHD+ (60%) absorbs ~55% of raw damage
        st.set_power_routing(60, 20, 20)
        hull_before = st.hull
        with mock.patch("core.ship_state.random.randint", return_value=12):
            res_shd = st.process_enemy_return_fire(provoked_target="Raider Alpha")
        self.assertIsNotNone(res_shd)
        self.assertTrue(res_shd["hit"])
        self.assertEqual(res_shd["shield_absorbed"], 7)  # round(12 * 0.55) == 7
        self.assertEqual(res_shd["hull_dmg"], 5)
        self.assertEqual(st.hull, hull_before - 5)

        # 4. ENG+ (60%) dodges when random roll < 0.35
        st.set_power_routing(20, 20, 60)
        with mock.patch("core.ship_state.random.random", return_value=0.10):
            res_eng = st.process_enemy_return_fire(provoked_target="Raider Alpha")
        self.assertIsNotNone(res_eng)
        self.assertTrue(res_eng["dodged"])

    def test_faction_consequence_events_all_outcomes(self) -> None:
        scenarios = [
            ({"FLEET": 4, "SYNDICATE": 0, "SCIENCE": 0}, "FLEET_ALLY", False),
            ({"FLEET": 0, "SYNDICATE": 4, "SCIENCE": 0}, "SYNDICATE_ALLY", False),
            ({"FLEET": 0, "SYNDICATE": 0, "SCIENCE": 4}, "SCIENCE_ALLY", False),
            ({"FLEET": -4, "SYNDICATE": 0, "SCIENCE": 0}, "FLEET_HOSTILE", True),
            ({"FLEET": 0, "SYNDICATE": -4, "SCIENCE": 0}, "SYNDICATE_HOSTILE", True),
        ]
        for lang in ("DE", "EN", "PL"):
            for rep, expected_kind, expected_hostile in scenarios:
                st = _make_state("ISS FACTION", "horizon", "kepler_nebula", language=lang)
                st.hull = 50
                st.fuel = 50
                st.energy = 50
                st.torpedoes = 1
                st.reputation = dict(rep)
                st.faction_event_cooldown = 0
                with mock.patch("core.ship_state.random.random", return_value=0.10):
                    ev = st.process_faction_events()
                self.assertIsNotNone(ev, f"Expected faction event for {expected_kind}/{lang}")
                self.assertEqual(ev["kind"], expected_kind)
                self.assertEqual(ev["hostile"], expected_hostile)
                self.assertEqual(st.faction_event_cooldown, 4)
                if expected_hostile:
                    self.assertEqual(st.alert_level, "RED")
                    self.assertTrue(any(c.get("label") == ev["label"] for c in st.radar_contacts))

                # Cooldown prevents immediate re-trigger
                self.assertIsNone(st.process_faction_events())
                self.assertEqual(st.faction_event_cooldown, 3)

        # Round-trip serialization preserves faction_event_cooldown
        st2 = _make_state("ISS RT", "horizon", "kepler_nebula", language="DE")
        st2.faction_event_cooldown = 3
        restored = ShipState.from_dict(st2.to_dict())
        self.assertEqual(restored.faction_event_cooldown, 3)

    def test_officer_intercom_tone_reactions(self) -> None:
        st = _make_state("ISS CREW", "horizon", "kepler_nebula", language="DE")
        st.mature_mode = True
        st.crew_stress = 50
        st.crew_loyalty = 70

        tone_r = st.react_officer_intercom_tone("ENGINEERING", "Danke Chief, super Arbeit, ich vertraue dir!")
        self.assertEqual(tone_r, "REASSURE")
        self.assertEqual(st.crew_stress, 42)
        self.assertEqual(st.crew_loyalty, 75)

        tone_i = st.react_officer_intercom_tone("NAV", "Planst du eine Meuterei oder Sabotage?")
        self.assertEqual(tone_i, "INTERROGATE")
        self.assertIn(st.crew_profiles["NAV"]["mood"], ("SUSPICIOUS", "COLD"))

        tone_ins = st.react_officer_intercom_tone("ENGINEERING", "Halt dein Maul, du Idiot!")
        self.assertEqual(tone_ins, "INSULT")
        self.assertEqual(st.crew_loyalty, 72)

        tone_anec = st.react_officer_intercom_tone("NAV", "Erzähl mir eine Anekdote aus deiner Vergangenheit.")
        self.assertEqual(tone_anec, "ANECDOTE")


class TestLLMClientParsingStreamingAndIntercom(unittest.TestCase):
    """Verify JSON salvage, sampling controls, offline officer intercom, and SSE sentence streaming."""

    def test_json_salvage_and_clean_answer(self) -> None:
        broken = (
            '{"dialog": [{"speaker": "COMMS", "text": "Nur statisches Brummen." ], '
            '"log_summary": "Pulsar entdeckt.", "mission_progress": 5, '
            '"state_delta": {"hull": 0, "energy": -3, "fuel": -1, "alert_level": "GREEN"}}'
        )
        parsed = _extract_json_object(broken)
        self.assertEqual(parsed["log_summary"], "Pulsar entdeckt.")
        self.assertEqual(parsed["dialog"][0]["speaker"], "COMMS")
        self.assertEqual(parsed["dialog"][0]["text"], "Nur statisches Brummen.")

        leaked = 'Nur statisches Brummen." ], "log_summary": "foo"}'
        self.assertEqual(_clean_spoken_answer(leaked), "Nur statisches Brummen.")

    def test_sampling_params_clamping_and_offline_intercom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = LLMClient(base_url="http://127.0.0.1:1", base_dir=Path(tmp))
            client.set_sampling_params(
                temperature=0.82,
                top_p=0.90,
                repeat_penalty=1.12,
                repeat_last_n=384,
                presence_penalty=0.20,
                frequency_penalty=0.08,
            )
            self.assertAlmostEqual(client.temperature, 0.82)
            self.assertAlmostEqual(client.top_p, 0.90)
            self.assertAlmostEqual(client.repeat_penalty, 1.12)
            self.assertEqual(client.repeat_last_n, 384)
            self.assertAlmostEqual(client.presence_penalty, 0.20)
            self.assertAlmostEqual(client.frequency_penalty, 0.08)

            # Offline officer intercom works cleanly across DE/EN/PL without live server
            client._server_available = False
            with mock.patch.object(client, "probe_running_server", return_value=False):
                for lang in ("DE", "EN", "PL"):
                    st = _make_state("ISS COM", "horizon", "kepler_nebula", language=lang)
                    for role in ("AI", "ENGINEERING", "NAV"):
                        res = client.talk_to_officer(st, role, "Danke für deinen Einsatz!")
                        self.assertEqual(res["speaker"], role)
                        self.assertTrue(len(res["answer"]) >= 5)

    def test_stream_json_answer_emits_sentences_incrementally(self) -> None:
        sse_chunks = [
            '{"answer": "Erster Satz über den Reaktor ist vollständig. ',
            'Zweiter Satz über die Deflektorschilde folgt sofort! ',
            'Und ein kurzer dritter Satz."}',
        ]

        class _FakeStreamResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self):
                for part in sse_chunks:
                    yield "data: " + json.dumps({"choices": [{"delta": {"content": part}}]})
                yield "data: [DONE]"

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, *args, **kwargs):
                return _FakeStreamResp()

        emitted: list[tuple[str, str]] = []
        with tempfile.TemporaryDirectory() as tmp:
            client = LLMClient(base_url="http://127.0.0.1:1", base_dir=Path(tmp))
            with mock.patch("core.llm_client.httpx.Client", _FakeClient):
                raw_text, count = client._stream_json_answer(
                    {"messages": []},
                    timeout_s=10.0,
                    speaker="ENGINEERING",
                    on_sentence=lambda spk, txt: emitted.append((spk, txt)),
                )

        self.assertGreaterEqual(count, 2)
        self.assertEqual(count, len(emitted))
        self.assertTrue(all(spk == "ENGINEERING" for spk, _ in emitted))
        joined = " ".join(txt for _, txt in emitted)
        self.assertIn("Reaktor", joined)
        self.assertIn("Deflektorschilde", joined)
        self.assertIn("dritter Satz", joined)
        self.assertIn("Erster Satz", raw_text)


class TestQtBridgeAndDialogs(unittest.TestCase):
    """Native Qt UI smoke tests covering Viewscreen, Settings, PreFlight, Localization & Intercom."""

    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_viewscreen_enemy_fire_and_dialogs(self) -> None:
        from ui.preflight_dialog import PreFlightDialog
        from ui.settings_dialog import AudioSettingsDialog
        from ui.viewscreen_widget import MainViewscreenWidget

        vs = MainViewscreenWidget()
        vs.resize(520, 170)
        vs.set_scene_state(
            sector_id="kepler_nebula",
            sector_title="Kepler-Nebel",
            alert_level="RED",
            engine_power=33,
            shield_power=60,
            contacts=[{"kind": "SHIP", "dist": 0.45, "deg": 110, "label": "Raider", "hostile": True}],
            locked_target="Raider",
        )
        vs.trigger_enemy_fire("Raider", dodged=False)
        pix1 = vs.grab()
        self.assertGreater(pix1.width(), 0)
        vs.trigger_enemy_fire("Raider", dodged=True)
        pix2 = vs.grab()
        self.assertGreater(pix2.width(), 0)
        vs.stop()
        vs.close()

        with tempfile.TemporaryDirectory() as tmp:
            cfg = ConfigManager(base_dir=Path(tmp))
            eng = SoundEngine(base_dir=Path(tmp))
            client = LLMClient(base_url="http://127.0.0.1:1", base_dir=Path(tmp))
            client._server_available = False
            try:
                from PySide6.QtWidgets import QTabWidget

                dlg_s = AudioSettingsDialog(eng, config=cfg, language="DE")
                tab_w = dlg_s.findChild(QTabWidget)
                self.assertIsNotNone(tab_w)
                self.assertEqual(tab_w.count(), 3)
                dlg_s.close()

                tts = TTSPipeline(sound_engine=eng, base_dir=SUBSPACE_DIR)
                with mock.patch.object(client, "probe_running_server", return_value=False):
                    dlg_p = PreFlightDialog(
                        llm_client=client,
                        tts_pipeline=tts,
                        config=cfg,
                    )
                    self.assertGreaterEqual(dlg_p.lang_combo.count(), 3)
                    dlg_p.close()
            finally:
                eng.shutdown()

    def test_bridge_window_localization_and_intercom_mentions(self) -> None:
        from ui.bridge_window import BridgeWindow

        with tempfile.TemporaryDirectory() as tmp:
            cfg = ConfigManager(base_dir=Path(tmp))
            eng = SoundEngine(base_dir=Path(tmp))
            tts = TTSPipeline(sound_engine=eng, base_dir=SUBSPACE_DIR)
            client = LLMClient(base_url="http://127.0.0.1:1", base_dir=Path(tmp))
            client._server_available = False
            st = _make_state("SSV VALKYRIE-IV", "valkyrie", "kepler_nebula", language="DE")

            # Prevent opening turn network/worker launch during unit test
            with mock.patch.object(BridgeWindow, "_start_mission_opening", lambda self: None):
                win = BridgeWindow(
                    ship_state=st,
                    llm_client=client,
                    sound_engine=eng,
                    tts_pipeline=tts,
                    config=cfg,
                )
            try:
                # 1. DE / EN / PL left/mid/right HUD localization checks
                expected_headers = {
                    "DE": ("SYSTEM-TELEMETRIE", "HÜLLENINTEGRITÄT", "TRANSKRIPT", "TAKTISCHE KOMMANDOKONSOLE"),
                    "EN": ("SYSTEM TELEMETRY", "HULL INTEGRITY", "TRANSCRIPT", "TACTICAL COMMAND CONSOLE"),
                    "PL": ("TELEMETRIA SYSTEMU", "INTEGRALNOŚĆ KADŁUBA", "TRANSKRYPT", "TAKTYCZNA KONSOLA"),
                }
                for lang, (telem, hull, trans, cmd) in expected_headers.items():
                    win.state.language = lang  # type: ignore[assignment]
                    win._apply_bridge_language()
                    win._refresh_telemetry_ui()
                    self.assertEqual(win.telem_hdr_lbl.text(), telem)
                    self.assertEqual(win.hull_lbl.text(), hull)
                    self.assertEqual(win.trans_hdr_lbl.text(), trans)
                    self.assertEqual(win.cmd_hdr_lbl.text(), cmd)

                # 1b. Clickable crew link in TACTICAL INTEL syncs Intercom target + F2 button
                win.state.language = "DE"
                win._apply_bridge_language()
                win._on_intel_link_clicked("intercom:ENGINEERING")
                self.assertEqual(win.intercom_target_combo.currentData(), "ENGINEERING")
                self.assertEqual(win.com_ai_btn.text(), "🎙 ENG (F2)")

                # 1c. Artifact button auto-hides at 0 and appears when an artifact is present
                win.state.artifacts = []
                win._refresh_telemetry_ui()
                self.assertTrue(win.use_artifact_btn.isHidden())
                win.state.artifacts = ["CHRONO_CAPACITOR"]
                win._refresh_telemetry_ui()
                self.assertFalse(win.use_artifact_btn.isHidden())
                self.assertIn("ARTEFAKT", win.use_artifact_btn.text())

                # 1d. Compact LLM status label shortens verbose filenames cleanly
                client._server_available = True
                client._model_name = "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.i1-Q4_K_M.gguf"
                client._last_tokens_per_sec = 32.8
                short_lbl = client.compact_status_label
                self.assertIn("Q4_K_M", short_lbl)
                self.assertIn("32.8 tok/s", short_lbl)
                self.assertLess(len(short_lbl), 48)
                client._server_available = False

                # 2. Decoding banner wordWrap prevents horizontal clipping
                self.assertTrue(win.decoding_banner.wordWrap())

                # 3. @eng / @nav / @ai / @<officer_name> mention parser
                win.state.crew_names["ENGINEERING"] = "Chief Nadia Volkov"
                win.state.crew_names["NAV"] = "Lt. Zara Chen"
                self.assertEqual(win._parse_intercom_mention("@eng Status vom Kern?"), ("ENGINEERING", "Status vom Kern?"))
                self.assertEqual(win._parse_intercom_mention("@nav Kurs prüfen"), ("NAV", "Kurs prüfen"))
                self.assertEqual(win._parse_intercom_mention("@ai 100+300"), ("AI", "100+300"))
                self.assertEqual(win._parse_intercom_mention("@nadia Wie geht es dir?"), ("ENGINEERING", "Wie geht es dir?"))
                self.assertEqual(win._parse_intercom_mention("@zara Ausweichkurs?"), ("NAV", "Ausweichkurs?"))
                self.assertEqual(win._parse_intercom_mention("Volle Kraft voraus"), (None, "Volle Kraft voraus"))

                # 4. Enemy return fire bridge hook updates state + viewscreen
                win.state.radar_contacts = [
                    {
                        "kind": "SHIP",
                        "dist": 0.4,
                        "deg": 90.0,
                        "label": "Raider X",
                        "hostile": True,
                        "hp": 30,
                        "max_hp": 30,
                        "shield": 10,
                        "max_shield": 10,
                    }
                ]
                win.state.evasive_shield_active = True
                fired = win._trigger_enemy_return_fire_if_any(provoked_target="Raider X")
                self.assertTrue(fired)
            finally:
                # Close cleanly without writing to real workspace files
                win._save_autosave = lambda: None  # type: ignore[method-assign]
                win._save_all_config = lambda: None  # type: ignore[method-assign]
                win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
