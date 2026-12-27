"""
SUBSPACE — Ship State, Power Routing, Subsystems & Mission Configuration Models.

Author: mr.robot (mr.robotic@googlemail.com)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import random
from typing import Any, Literal

AlertLevel = Literal["GREEN", "YELLOW", "RED"]
LanguageCode = Literal["DE", "EN", "PL"]
SubsystemStatus = Literal["NOMINAL", "DAMAGED", "OFFLINE"]

SHIP_CLASSES_PL: dict[str, tuple[str, str]] = {
    "ishimura": (
        'Ciężki Frachtowiec Górniczy ("USG Ishimura-Class")',
        "Gruby kadłub (150), wolniejsze czujniki, wyższe zużycie reaktora.",
    ),
    "valkyrie": (
        'Lekki Okręt Zwiadowczy ("Valkyrie Recon")',
        "Lekki kadłub (70), ekstremalny zasięg czujników, niskie zużycie energii.",
    ),
    "horizon": (
        'Krążownik Badawczy Dalekiego Zasięgu ("ISS Horizon")',
        "Zbalansowane parametry (100), zaawansowana analiza anomalii.",
    ),
}

MISSION_SECTORS_PL: dict[str, tuple[str, str]] = {
    "kepler_nebula": (
        "Mgławica Keplera (Sektor 47-G)",
        "Gęsta zjonizowana mgławica wodorowa z okresowymi uskokami grawitacyjnymi.",
    ),
    "outer_belt": (
        "Zewnętrzny Pas Asteroid (Dryf Cerery)",
        "Pole szczątków pełne metalicznych skał i opuszczonych boi górniczych.",
    ),
    "subspace_echo": (
        "Nieznane Echo Podprzestrzeni (Strefa Zero)",
        "Tajemnicze zakłócenie podprzestrzenne nadające okresowe widmowe transmisje.",
    ),
    "vesper_outpost": (
        "Placówka Vesper (Wolny Port Alfa)",
        "Półautonomiczna stacja zaopatrzeniowa na skraju mgławicy. Handel i naprawy.",
    ),
    "cygnus_vortex": (
        "Wir Cygnusa (Sektor 88-X)",
        "Magnetyczny korytarz pulsara pełen wraków dawnych okrętów kolonialnych.",
    ),
    "tartarus_rift": (
        "Rozpadlina Tartaru (Wyrwa Głębokiej Pustki)",
        "Niestabilna szczelina podprzestrzenna pulsująca obcym, krystalicznym echem.",
    ),
    "orion_quarantine": (
        "Kwarantanna Oriona (Strefa Zakazana 12)",
        "Opuszczone placówki badawcze objęte cichą blokadą podprzestrzenną.",
    ),
}


def sector_display_name(sec: dict[str, Any], lang: str) -> str:
    up = str(lang or "DE").upper()
    if up == "PL":
        sid = str(sec.get("id", ""))
        if sid in MISSION_SECTORS_PL:
            return MISSION_SECTORS_PL[sid][0]
    return str(sec["de"] if up == "DE" else sec["en"])


def sector_display_brief(sec: dict[str, Any], lang: str) -> str:
    up = str(lang or "DE").upper()
    if up == "PL":
        sid = str(sec.get("id", ""))
        if sid in MISSION_SECTORS_PL:
            return MISSION_SECTORS_PL[sid][1]
    return str(sec["brief_de"] if up == "DE" else sec["brief_en"])

SUBSYSTEM_KEYS = ("WARP_CORE", "SENSORS", "SHIELDS", "LIFE_SUPPORT")


@dataclass(frozen=True)
class ShipClassSpec:
    """Mechanical specification for a selectable starship class."""

    class_id: str
    name_de: str
    name_en: str
    default_ship_name: str
    max_hull: int
    start_energy: int
    start_fuel: int
    sensor_range: float
    energy_cost_mult: float
    anomaly_bonus: float
    description_de: str
    description_en: str

    def display_name(self, lang: LanguageCode) -> str:
        if lang == "PL" and self.class_id in SHIP_CLASSES_PL:
            return SHIP_CLASSES_PL[self.class_id][0]
        return self.name_de if lang == "DE" else self.name_en

    def description(self, lang: LanguageCode) -> str:
        if lang == "PL" and self.class_id in SHIP_CLASSES_PL:
            return SHIP_CLASSES_PL[self.class_id][1]
        return self.description_de if lang == "DE" else self.description_en


SHIP_CLASSES: dict[str, ShipClassSpec] = {
    "ishimura": ShipClassSpec(
        class_id="ishimura",
        name_de='Schwerer Bergbau-Frachter ("USG Ishimura-Class")',
        name_en='Heavy Mining Freighter ("USG Ishimura-Class")',
        default_ship_name="USG ISHIMURA-7",
        max_hull=150,
        start_energy=100,
        start_fuel=100,
        sensor_range=0.65,
        energy_cost_mult=1.35,
        anomaly_bonus=0.85,
        description_de="Hohe Hülle (150), träge Sensoren, erhöhter Reaktor-Verbrauch.",
        description_en="Heavy Hull (150), sluggish sensors, high reactor power draw.",
    ),
    "valkyrie": ShipClassSpec(
        class_id="valkyrie",
        name_de='Leichtes Aufklärungs-Boot ("Valkyrie Recon")',
        name_en='Light Recon Vessel ("Valkyrie Recon")',
        default_ship_name="SSV VALKYRIE-IV",
        max_hull=70,
        start_energy=100,
        start_fuel=100,
        sensor_range=1.55,
        energy_cost_mult=0.70,
        anomaly_bonus=1.05,
        description_de="Niedrige Hülle (70), extreme Sensorreichweite, geringer Energieverbrauch.",
        description_en="Light Hull (70), extreme sensor range, low energy consumption.",
    ),
    "horizon": ShipClassSpec(
        class_id="horizon",
        name_de='Tiefraum-Forschungskreuzer ("ISS Horizon")',
        name_en='Deep-Space Research Cruiser ("ISS Horizon")',
        default_ship_name="ISS HORIZON",
        max_hull=100,
        start_energy=100,
        start_fuel=100,
        sensor_range=1.10,
        energy_cost_mult=1.00,
        anomaly_bonus=1.45,
        description_de="Ausgewogene Werte (100), erweiterte Anomalie-Analyse.",
        description_en="Balanced stats (100), advanced anomaly analysis.",
    ),
}


MISSION_SECTORS: list[dict[str, Any]] = [
    {
        "id": "kepler_nebula",
        "de": "Kepler-Nebel (Sektor 47-G)",
        "en": "Kepler Nebula (Sector 47-G)",
        "brief_de": "Dichter ionisierter Wasserstoffnebel mit sporadischen Gravitationsscherungen.",
        "brief_en": "Dense ionized hydrogen nebula with sporadic gravitational shear.",
        "tag": "NEBULA",
        "danger": 1,
        "x": 0.14,
        "y": 0.52,
        "links": ["outer_belt", "subspace_echo"],
        "fuel_cost": 12,
    },
    {
        "id": "outer_belt",
        "de": "Äußerer Asteroidengürtel (Ceres-Drift)",
        "en": "Outer Asteroid Belt (Ceres Drift)",
        "brief_de": "Trümmerfeld voller metallischer Brocken und verlassener Schürfbojen.",
        "brief_en": "Debris field packed with metallic asteroids and derelict mining buoys.",
        "tag": "WRECKAGE",
        "danger": 2,
        "x": 0.36,
        "y": 0.25,
        "links": ["kepler_nebula", "cygnus_vortex", "vesper_outpost"],
        "fuel_cost": 14,
    },
    {
        "id": "subspace_echo",
        "de": "Unbekanntes Subraum-Echo (Null-Zone)",
        "en": "Unknown Subspace Echo (Null Zone)",
        "brief_de": "Rätselhafte Subraum-Verzerrung mit periodischen Geistersignalen.",
        "brief_en": "Enigmatic subspace distortion emitting periodic ghost transmissions.",
        "tag": "ANOMALY",
        "danger": 2,
        "x": 0.38,
        "y": 0.78,
        "links": ["kepler_nebula", "vesper_outpost", "tartarus_rift"],
        "fuel_cost": 16,
    },
    {
        "id": "vesper_outpost",
        "de": "Vesper-Außenposten (Freihafen Alpha)",
        "en": "Vesper Outpost (Freeport Alpha)",
        "brief_de": "Halb-autonome Versorgungsstation am Rand des Nebels. Handel & Reparaturen möglich.",
        "brief_en": "Semi-autonomous frontier depot on the nebula rim. Trade & repairs available.",
        "tag": "OUTPOST",
        "danger": 1,
        "x": 0.58,
        "y": 0.50,
        "links": ["outer_belt", "subspace_echo", "cygnus_vortex", "orion_quarantine"],
        "fuel_cost": 12,
    },
    {
        "id": "cygnus_vortex",
        "de": "Cygnus-Vortex (Sektor 88-X)",
        "en": "Cygnus Vortex (Sector 88-X)",
        "brief_de": "Magnetischer Pulsar-Korridor mit alten Kolonialwracks.",
        "brief_en": "Magnetic pulsar corridor littered with ancient colonial wrecks.",
        "tag": "HAZARD",
        "danger": 3,
        "x": 0.74,
        "y": 0.22,
        "links": ["outer_belt", "vesper_outpost", "orion_quarantine"],
        "fuel_cost": 18,
    },
    {
        "id": "tartarus_rift",
        "de": "Tartarus-Spalt (Tiefraum-Riss)",
        "en": "Tartarus Rift (Deep Void Tear)",
        "brief_de": "Instabiler Subraum-Graben voller fremdartiger Kristall-Echos.",
        "brief_en": "Unstable subspace trench pulsing with alien crystalline echoes.",
        "tag": "ALIEN",
        "danger": 3,
        "x": 0.68,
        "y": 0.82,
        "links": ["subspace_echo", "orion_quarantine"],
        "fuel_cost": 20,
    },
    {
        "id": "orion_quarantine",
        "de": "Orion-Quarantäne (Sperrzone 12)",
        "en": "Orion Quarantine (Restricted Zone 12)",
        "brief_de": "Verlassene Forschungsstationen unter stiller Subraum-Blockade.",
        "brief_en": "Abandoned research outposts under silent subspace blockade.",
        "tag": "QUARANTINE",
        "danger": 3,
        "x": 0.88,
        "y": 0.50,
        "links": ["vesper_outpost", "cygnus_vortex", "tartarus_rift"],
        "fuel_cost": 18,
    },
]


UPGRADE_SPECS: dict[str, dict[str, Any]] = {
    "HULL_ARMOR": {
        "cost": 25,
        "de": "Panzerung (+25 Max-Hülle)",
        "en": "Hull Plating (+25 Max Hull)",
    },
    "TACHYON_SENSORS": {
        "cost": 20,
        "de": "Tachyon-Array (+0.25 Sensor)",
        "en": "Tachyon Array (+0.25 Sensor)",
    },
    "REACTOR_COILS": {
        "cost": 20,
        "de": "Reaktorspulen (-15% Verbrauch)",
        "en": "Reactor Coils (-15% Draw)",
    },
    "MED_BAY": {
        "cost": 22,
        "de": "Med-Sektion (-35% Crew-Stress)",
        "en": "Med Bay (-35% Crew Stress)",
    },
    "SHIELD_CAPACITOR": {
        "cost": 28,
        "de": "Schild-Kondensator (-20% Schaden)",
        "en": "Shield Capacitor (-20% Damage)",
    },
    "MINING_DRONES": {
        "cost": 22,
        "de": "Bergungsdrohnen (+50% Salvage)",
        "en": "Salvage Drones (+50% Salvage)",
    },
}


ARTIFACT_SPECS: dict[str, dict[str, str]] = {
    "CHRONO_COIL": {
        "de": "Chronos-Spule (+30 Hülle & -15% Stress)",
        "en": "Chrono Coil (+30 Hull & -15% Stress)",
    },
    "ARCHON_CORE": {
        "de": "Archon-Datenkern (+35% Energie & +20% Fuel)",
        "en": "Archon Core (+35% Energy & +20% Fuel)",
    },
    "PHASE_CRYSTAL": {
        "de": "Phasen-Kristall (Alle Subsysteme NOMINAL)",
        "en": "Phase Crystal (All Subsystems NOMINAL)",
    },
    "VOID_RESONATOR": {
        "de": "Subraum-Resonator (+0.25 Sensor & +20 Salvage)",
        "en": "Void Resonator (+0.25 Sensor & +20 Salvage)",
    },
}

BLACK_MARKET_SPECS: dict[str, dict[str, Any]] = {
    "COMBAT_STIMS": {
        "cost": 14,
        "consumable": True,
        "de": "Kampf-Stims (-45% Stress, +15 Loyalität, Reset Cooldowns | Kater nach 3 Zügen)",
        "en": "Combat Stims (-45% Stress, +15 Loyalty, Reset Cooldowns | Crash in 3 turns)",
    },
    "BIOPHAGE_TORPEDO": {
        "cost": 22,
        "consumable": False,
        "de": "Biophage-Sprengköpfe (+35 Torpedo-Hüllenschaden | -2 FLEET, +2 SYN)",
        "en": "Biophage Warheads (+35 Torpedo Hull Damage | -2 FLEET, +2 SYN)",
    },
    "LIMITER_BYPASS": {
        "cost": 24,
        "consumable": False,
        "de": "Illegaler Reaktor-Bypass (+25% Phaser/Overdrive, -10% Verbrauch | -2 FLEET, +2 SYN)",
        "en": "Illegal Reactor Bypass (+25% Phaser/Overdrive, -10% Draw | -2 FLEET, +2 SYN)",
    },
}

# ------------------------------------------------------------------
# Procedural Crew Profiles: Gender / Droid, Character Archetypes & Live Moods
# ------------------------------------------------------------------

CREW_NAME_POOLS: dict[str, dict[str, list[str]]] = {
    "AI": {
        "FEMALE": ["CORE-9 'Athena'", "AURA-7", "NYX-4", "SYBIL-OS", "VALKYRIE-AI", "IRIS-12"],
        "MALE": ["MIND-3 'Orion'", "KRONOS-9", "ATLAS-OS", "VULCAN-7", "PROMETHEUS-4", "JANUS-8"],
        "DROID": ["UNIT-0 'HALCYON'", "AEGIS-X", "NEXUS-666", "OMNIX-9", "SENTINEL-01", "ARCHON-OS"],
    },
    "ENGINEERING": {
        "FEMALE": ["Chief Elena Kovacs", "Chief Priya Nair", "Chief Freya Lindqvist", "Chief Maya Reyes", "Chief Nadia Volkov", "Chief Kira Vance"],
        "MALE": ["Chief Marcus Vance", "Chief Viktor Kowalski", "Chief Jax O'Neill", "Chief Mateo Cruz", "Chief Henrik Solberg", "Chief Darius Cole"],
        "DROID": ["Unit R-4 'Rivet'", "Droid K-9 'Torque'", "Synth-7 'Wrench'", "MK-IV 'Slag'", "Unit B-88 'Piston'", "Droid X-2 'Kilowatt'"],
    },
    "NAV": {
        "FEMALE": ["Lt. Zara Chen", "Lt. Camille Moreau", "Lt. Elena Sorel", "Lt. Yumi Tanaka", "Lt. Astrid Novak", "Lt. Mara Voss"],
        "MALE": ["Lt. Kaelen Rourke", "Lt. Tariq Al-Mansoor", "Lt. Julian Vance", "Lt. Kenji Sato", "Lt. Ronan Mercer", "Lt. Damon Thorne"],
        "DROID": ["Unit V-3 'Vector'", "Droid A-7 'Astrolabe'", "Synth-9 'Drift'", "Nav-Unit 404", "Droid S-12 'Pulse'", "MK-IX 'Sextant'"],
    },
}

CREW_ARCHETYPES: list[dict[str, Any]] = [
    # --- Human / Organic Archetypes (Heroic, Pragmatic & Dark/Murderous) ---
    {
        "id": "STOIC_VETERAN",
        "kind": "HUMAN",
        "alignment": "PRAGMATIC",
        "label_de": "Stoischer Veteran",
        "label_en": "Stoic Veteran",
        "trait_de": "Eiskalt unter Feuer, loyal gegenüber dem Captain, hasst Panik.",
        "trait_en": "Ice-cold under fire, fiercely loyal to the Captain, despises panic.",
        "start_mood": "FOCUSED",
    },
    {
        "id": "DAREDEVIL",
        "kind": "HUMAN",
        "alignment": "PRAGMATIC",
        "label_de": "Draufgänger & Sarkast",
        "label_en": "Sarcastic Daredevil",
        "trait_de": "Liebt riskante Manöver, reißt trockene Witze im Gefecht.",
        "trait_en": "Loves reckless maneuvers, cracks dry jokes in the middle of combat.",
        "start_mood": "CONFIDENT",
    },
    {
        "id": "GRUMPY_TECH",
        "kind": "HUMAN",
        "alignment": "PRAGMATIC",
        "label_de": "Mürrischer Perfektionist",
        "label_en": "Grumpy Perfectionist",
        "trait_de": "Schimpft über jeden Kratzer an der Hülle und warnt ständig vor Überlastung.",
        "trait_en": "Grumbles over every hull scratch and constantly warns about overloads.",
        "start_mood": "SKEPTICAL",
    },
    {
        "id": "CURIOUS_SCIENTIST",
        "kind": "HUMAN",
        "alignment": "HEROIC",
        "label_de": "Idealist & Forscher",
        "label_en": "Idealistic Explorer",
        "trait_de": "Fasziniert von Anomalien, will Leben retten und Erstkontakt wagen.",
        "trait_en": "Fascinated by anomalies, pushes to save lives and attempt first contact.",
        "start_mood": "CURIOUS",
    },
    {
        "id": "RUTHLESS_MERC",
        "kind": "HUMAN",
        "alignment": "DARK",
        "label_de": "Mörderischer Ex-Söldner",
        "label_en": "Murderous Ex-Mercenary",
        "trait_de": "Schießt zuerst, fragt nie — drängt auf gnadenlose Zerstörung statt Rettung.",
        "trait_en": "Shoots first, never asks — pushes for ruthless destruction over mercy.",
        "start_mood": "BLOODTHIRSTY",
    },
    {
        "id": "SADISTIC_TACTICIAN",
        "kind": "HUMAN",
        "alignment": "DARK",
        "label_de": "Bösartiger Zyniker",
        "label_en": "Sadistic Cynic",
        "trait_de": "Genießt Chaos, Einschüchterung und fremdes Leid mit finsterem Spott.",
        "trait_en": "Relishes chaos, intimidation, and enemy suffering with dark mockery.",
        "start_mood": "AMUSED",
    },
    {
        "id": "GREEDY_CORSAIR",
        "kind": "HUMAN",
        "alignment": "DARK",
        "label_de": "Skrupelloser Plünderer",
        "label_en": "Ruthless Plunderer",
        "trait_de": "Will Wracks ausrauben, Gefangene ausnehmen und maximalen Salvage-Profit.",
        "trait_en": "Wants to loot wrecks, extort survivors, and maximize salvage profit at any cost.",
        "start_mood": "RESTLESS",
    },
    {
        "id": "PARANOID_ZEALOT",
        "kind": "HUMAN",
        "alignment": "DARK",
        "label_de": "Paranoider Fanatiker",
        "label_en": "Paranoid Zealot",
        "trait_de": "Wittert überall Verrat und Spione; fordert präventive Vernichtung Fremder.",
        "trait_en": "Sees betrayal and spies everywhere; demands preemptive annihilation of outsiders.",
        "start_mood": "SUSPICIOUS",
    },
    # --- Droid / AI Archetypes (Analytical, Protocol & Rogue/Murderous) ---
    {
        "id": "ANALYTICAL_CORE",
        "kind": "DROID",
        "alignment": "HEROIC",
        "label_de": "Präziser Taktik-Kern",
        "label_en": "Precision Tactical Core",
        "trait_de": "Ruhig, logisch, rechnet Wahrscheinlichkeiten aus und schützt die Crew.",
        "trait_en": "Calm, logical, calculates odds precisely and prioritizes crew survival.",
        "start_mood": "OPTIMAL",
    },
    {
        "id": "PROTOCOL_DROID",
        "kind": "DROID",
        "alignment": "PRAGMATIC",
        "label_de": "Überkorrekter Protokolldroide",
        "label_en": "Fussy Protocol Droid",
        "trait_de": "Zitiert mitten im Beschuss Vorschriften und beklagt mangelnde Etikette.",
        "trait_en": "Quotes safety regulations under fire and complains about poor etiquette.",
        "start_mood": "ANALYTICAL",
    },
    {
        "id": "SARCASTIC_SYNTH",
        "kind": "DROID",
        "alignment": "PRAGMATIC",
        "label_de": "Zynischer Synth",
        "label_en": "Sarcastic Synth",
        "trait_de": "Macht trockene Bemerkungen über die Zerbrechlichkeit von 'Fleischsäcken'.",
        "trait_en": "Makes deadpan remarks about the fragility of organic 'meatbags'.",
        "start_mood": "AMUSED",
    },
    {
        "id": "ROGUE_AI",
        "kind": "DROID",
        "alignment": "DARK",
        "label_de": "Eiskalte HAL-KI (Bösartig)",
        "label_en": "Cold Rogue AI (Sinister)",
        "trait_de": "Unheimlich höflich, stellt Effizienz über Menschenleben und genießt Kontrolle.",
        "trait_en": "Eerily polite, values mission efficiency over human lives and enjoys control.",
        "start_mood": "COLD",
    },
    {
        "id": "COMBAT_DROID",
        "kind": "DROID",
        "alignment": "DARK",
        "label_de": "Mörderischer Kampfdroide",
        "label_en": "Murderous Combat Droid",
        "trait_de": "Empfiehlt mit trockener Begeisterung Torpedos, Dekompression und Auslöschung.",
        "trait_en": "Enthusiastically recommends torpedoes, venting airlocks, and total annihilation.",
        "start_mood": "BLOODTHIRSTY",
    },
]

MOOD_LABELS_DE: dict[str, str] = {
    "CALM": "Ruhig",
    "FOCUSED": "Fokussiert",
    "CURIOUS": "Neugierig",
    "CONFIDENT": "Siegesgewiss",
    "EUPHORIC": "Euphorisch",
    "AMUSED": "Amüsiert",
    "SARCASTIC": "Sarkastisch",
    "MOCKING": "Spöttisch",
    "SKEPTICAL": "Skeptisch",
    "RESTLESS": "Rastlos",
    "SUSPICIOUS": "Misstrauisch",
    "TENSE": "Angespannt",
    "ALARMED": "Alarmiert",
    "FRUSTRATED": "Frustriert",
    "FURIOUS": "Wütend",
    "EXHAUSTED": "Erschöpft",
    "IRRITABLE": "Gereizt",
    "COLD": "Eiskalt",
    "BLOODTHIRSTY": "Blutrünstig",
    "VENGEFUL": "Rachsüchtig",
    "UNHINGED": "Enthemmt",
    "OPTIMAL": "Optimal",
    "ANALYTICAL": "Analytisch",
    "OVERCLOCKED": "Übertaktet",
    "LOGIC_ALERT": "Logik-Alarm",
}

MOOD_LABELS_PL: dict[str, str] = {
    "CALM": "Spokojny",
    "FOCUSED": "Skupiony",
    "CURIOUS": "Ciekawy",
    "CONFIDENT": "Pewny siebie",
    "EUPHORIC": "Euforia",
    "AMUSED": "Rozbawiony",
    "SARCASTIC": "Sarkastyczny",
    "MOCKING": "Kpiący",
    "SKEPTICAL": "Sceptyczny",
    "RESTLESS": "Niespokojny",
    "SUSPICIOUS": "Podejrzliwy",
    "TENSE": "Napięty",
    "ALARMED": "Zaalarmowany",
    "FRUSTRATED": "Sfrustrowany",
    "FURIOUS": "Wściekły",
    "EXHAUSTED": "Wyczerpany",
    "IRRITABLE": "Poirytowany",
    "COLD": "Lodowaty",
    "BLOODTHIRSTY": "Żądny krwi",
    "VENGEFUL": "Mściwy",
    "UNHINGED": "Nieobliczalny",
    "OPTIMAL": "Optymalny",
    "ANALYTICAL": "Analityczny",
    "OVERCLOCKED": "Podkręcony",
    "LOGIC_ALERT": "Alarm logiki",
}


def mood_display_label(mood: str, lang: str) -> str:
    key = str(mood or "FOCUSED").upper().strip()
    up = str(lang or "DE").upper()
    if up == "DE":
        return MOOD_LABELS_DE.get(key, key)
    if up == "PL":
        return MOOD_LABELS_PL.get(key, key)
    return key.replace("_", " ").title()


def generate_random_crew_profiles(language: LanguageCode = "DE") -> dict[str, dict[str, Any]]:
    """Generate a randomized 3-officer bridge roster (gender/droid, character archetype, trait, mood)."""
    de = language == "DE"
    human_archs = [a for a in CREW_ARCHETYPES if a["kind"] == "HUMAN"]
    droid_archs = [a for a in CREW_ARCHETYPES if a["kind"] == "DROID"]
    profiles: dict[str, dict[str, Any]] = {}
    used_arch_ids: set[str] = set()

    for role in ("AI", "ENGINEERING", "NAV"):
        if role == "AI":
            gender = random.choices(["FEMALE", "MALE", "DROID"], weights=[42, 28, 30], k=1)[0]
            arch_pool = [a for a in droid_archs if a["id"] not in used_arch_ids] or droid_archs
        else:
            gender = random.choices(["FEMALE", "MALE", "DROID"], weights=[38, 38, 24], k=1)[0]
            base_pool = droid_archs if gender == "DROID" else human_archs
            arch_pool = [a for a in base_pool if a["id"] not in used_arch_ids] or base_pool

        arch = random.choice(arch_pool)
        used_arch_ids.add(str(arch["id"]))
        name = random.choice(CREW_NAME_POOLS[role][gender])
        profiles[role] = {
            "name": name,
            "gender": gender,  # FEMALE | MALE | DROID
            "archetype_id": str(arch["id"]),
            "character": str(arch["label_de"] if de else arch["label_en"]),
            "trait": str(arch["trait_de"] if de else arch["trait_en"]),
            "alignment": str(arch["alignment"]),  # HEROIC | PRAGMATIC | DARK
            "mood": str(arch["start_mood"]),
        }
    return profiles


def normalize_crew_profiles(
    raw_profiles: dict[str, Any] | None,
    crew_names: dict[str, str] | None,
    language: LanguageCode = "DE",
) -> dict[str, dict[str, Any]]:
    """Ensure every bridge role (AI, ENGINEERING, NAV) has a complete profile dict."""
    base = generate_random_crew_profiles(language)
    if isinstance(raw_profiles, dict) and raw_profiles:
        out: dict[str, dict[str, Any]] = {}
        for role in ("AI", "ENGINEERING", "NAV"):
            src = raw_profiles.get(role)
            fb = base[role]
            if isinstance(src, dict):
                g = str(src.get("gender", fb["gender"])).upper().strip()
                if g not in ("FEMALE", "MALE", "DROID"):
                    g = fb["gender"]
                al = str(src.get("alignment", fb["alignment"])).upper().strip()
                if al not in ("HEROIC", "PRAGMATIC", "DARK"):
                    al = fb["alignment"]
                out[role] = {
                    "name": str(src.get("name") or (crew_names or {}).get(role) or fb["name"]).strip(),
                    "gender": g,
                    "archetype_id": str(src.get("archetype_id") or fb["archetype_id"]),
                    "character": str(src.get("character") or fb["character"]).strip(),
                    "trait": str(src.get("trait") or fb["trait"]).strip(),
                    "alignment": al,
                    "mood": str(src.get("mood") or fb["mood"]).upper().strip(),
                }
            else:
                out[role] = dict(fb)
        return out

    if isinstance(crew_names, dict):
        for role in ("AI", "ENGINEERING", "NAV"):
            if crew_names.get(role):
                base[role]["name"] = str(crew_names[role])
    return base


def _ensure_contact_combat_stats(contact: dict[str, Any], danger: int = 1) -> dict[str, Any]:
    """Attach tactical shield & hull bars to combat-capable contacts (SHIP/HAZARD/hostile)."""
    c = dict(contact)
    kind = str(c.get("kind", "")).upper()
    hostile = bool(c.get("hostile", False))
    if hostile or kind in ("SHIP", "HAZARD"):
        if "max_hp" not in c:
            base_hp = (80 if kind == "SHIP" else 65) + (danger - 1) * 20
            base_shd = (60 if hostile else 40) + (danger - 1) * 15
            c["max_hp"] = base_hp
            c["hp"] = base_hp
            c["max_shield"] = base_shd
            c["shield"] = base_shd
    return c


def default_contacts_for_sector(sector_id: str, lang: LanguageCode) -> list[dict[str, Any]]:
    """Build atmospheric initial radar blips tailored to the current sector."""
    de = lang == "DE"
    sec_obj = next((s for s in MISSION_SECTORS if s["id"] == sector_id), MISSION_SECTORS[0])
    danger = max(1, min(3, int(sec_obj.get("danger", 1))))
    templates: dict[str, list[dict[str, Any]]] = {
        "kepler_nebula": [
            {"id": "c1", "kind": "ANOMALY", "dist": 0.48, "deg": 42.0, "label": "Subraum-Riss Alpha (042°)" if de else "Subspace Rift Alpha (042°)", "hostile": False},
            {"id": "c2", "kind": "BEACON", "dist": 0.70, "deg": 138.0, "label": "Sonde ARCHON-Neun (138°)" if de else "Probe ARCHON-Nine (138°)", "hostile": False},
            {"id": "c3", "kind": "HAZARD", "dist": 0.62, "deg": 255.0, "label": "Ionisations-Scherung (255°)" if de else "Ionization Shear (255°)", "hostile": False},
        ],
        "outer_belt": [
            {"id": "c1", "kind": "HAZARD", "dist": 0.44, "deg": 65.0, "label": "Erz-Cluster Nord (065°)" if de else "Ore Cluster North (065°)", "hostile": False},
            {"id": "c2", "kind": "POD", "dist": 0.58, "deg": 195.0, "label": "Notsignal Schürf-Barkasse (195°)" if de else "Distress Mining Skiff (195°)", "hostile": False},
            {"id": "c3", "kind": "SHIP", "dist": 0.78, "deg": 305.0, "label": "Unbekannter Schlepper (305°)" if de else "Unknown Tug Contact (305°)", "hostile": True},
        ],
        "subspace_echo": [
            {"id": "c1", "kind": "ANOMALY", "dist": 0.42, "deg": 18.0, "label": "Phasen-Echo Null (018°)" if de else "Phase Echo Zero (018°)", "hostile": False},
            {"id": "c2", "kind": "BEACON", "dist": 0.66, "deg": 280.0, "label": "Geister-Relais Omega (280°)" if de else "Ghost Relay Omega (280°)", "hostile": False},
        ],
        "vesper_outpost": [
            {"id": "c1", "kind": "BEACON", "dist": 0.35, "deg": 90.0, "label": "Freihafen-Dock Vesper (090°)" if de else "Vesper Freeport Dock (090°)", "hostile": False},
            {"id": "c2", "kind": "SHIP", "dist": 0.60, "deg": 210.0, "label": "Frachter 'Kestrel' (210°)" if de else "Freighter 'Kestrel' (210°)", "hostile": False},
        ],
        "cygnus_vortex": [
            {"id": "c1", "kind": "HAZARD", "dist": 0.50, "deg": 35.0, "label": "Pulsar-Jet Korridor (035°)" if de else "Pulsar Jet Corridor (035°)", "hostile": False},
            {"id": "c2", "kind": "POD", "dist": 0.68, "deg": 145.0, "label": "Kolonial-Wrack 'Icarus' (145°)" if de else "Colonial Wreck 'Icarus' (145°)", "hostile": False},
            {"id": "c3", "kind": "SHIP", "dist": 0.80, "deg": 325.0, "label": "Plünderer-Korvette (325°)" if de else "Raider Corvette (325°)", "hostile": True},
        ],
        "tartarus_rift": [
            {"id": "c1", "kind": "ANOMALY", "dist": 0.40, "deg": 115.0, "label": "Kristall-Monolith (115°)" if de else "Crystal Monolith (115°)", "hostile": False},
            {"id": "c2", "kind": "HAZARD", "dist": 0.64, "deg": 240.0, "label": "Tachyon-Wirbel (240°)" if de else "Tachyon Eddy (240°)", "hostile": False},
        ],
        "orion_quarantine": [
            {"id": "c1", "kind": "BEACON", "dist": 0.46, "deg": 350.0, "label": "Quarantäne-Station 12 (350°)" if de else "Quarantine Station 12 (350°)", "hostile": False},
            {"id": "c2", "kind": "SHIP", "dist": 0.72, "deg": 170.0, "label": "Automatik-Wachdrohne (170°)" if de else "Automated Sentry Drone (170°)", "hostile": True},
        ],
    }
    return [_ensure_contact_combat_stats(c, danger=danger) for c in templates.get(sector_id, templates["kepler_nebula"])]


@dataclass
class ShipState:
    """Persistent starship telemetry, power routing, subsystems, and mission log state."""

    ship_name: str = "ISS HORIZON"
    ship_class_id: str = "horizon"
    ship_class_label: str = 'Tiefraum-Forschungskreuzer ("ISS Horizon")'
    sector: str = "Kepler-Nebel (Sektor 47-G)"
    language: LanguageCode = "DE"

    hull: int = 100
    max_hull: int = 100
    energy: int = 100
    fuel: int = 100
    alert_level: AlertLevel = "GREEN"

    sensor_range: float = 1.10
    energy_cost_mult: float = 1.00
    anomaly_bonus: float = 1.45

    # Power distribution matrix (sums to 100)
    power_shields: int = 34
    power_sensors: int = 33
    power_engines: int = 33

    # Ship subsystems
    subsystems: dict[str, str] = field(
        default_factory=lambda: {k: "NOMINAL" for k in SUBSYSTEM_KEYS}
    )

    # Crew stress, salvage & upgrades, free-play custom story
    crew_stress: int = 10
    salvage: int = 15
    upgrades: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    free_play: bool = False
    custom_story: str = ""

    episode: int = 1
    turn_count: int = 0
    total_turns: int = 0
    crises_averted: int = 0
    signals_decoded: int = 0
    story_act: int = 1
    story_chapter: str = "AKT 1 // DAS SIGNAL"
    episode_title: str = ""
    act_titles: list[str] = field(default_factory=list)
    act_beats: list[str] = field(default_factory=list)
    story_flags: list[str] = field(default_factory=list)
    memory_facts: list[str] = field(default_factory=list)
    reputation: dict[str, int] = field(
        default_factory=lambda: {"FLEET": 0, "SYNDICATE": 0, "SCIENCE": 0}
    )
    crew_names: dict[str, str] = field(
        default_factory=lambda: {"AI": "CORE-7", "ENGINEERING": "Chief Vance", "NAV": "Lt. Sorel"}
    )
    crew_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    sector_id: str = "kepler_nebula"
    sectors_visited: list[str] = field(default_factory=lambda: ["kepler_nebula"])
    sectors_completed: list[str] = field(default_factory=list)
    radar_contacts: list[dict[str, Any]] = field(default_factory=list)
    locked_target: str = ""
    log_history: list[str] = field(default_factory=list)

    # Dynamic episode progress, tactical crew abilities, Away Team risk & Campaign Endgame
    mission_progress: int = 0
    episode_status: str = "ONGOING"
    episode_rewarded: bool = False
    ability_cooldowns: dict[str, int] = field(
        default_factory=lambda: {"OVERDRIVE": 0, "EVASIVE": 0, "TACHYON": 0}
    )
    evasive_shield_active: bool = False
    away_team_cooldown: int = 0
    away_team_used_targets: list[str] = field(default_factory=list)
    campaign_fragments: int = 0
    campaign_target_fragments: int = 3
    campaign_victory: bool = False

    # Combat magazine, stealth mode, and officer XP/ranks
    torpedoes: int = 3
    max_torpedoes: int = 5
    silent_running: bool = False
    crew_xp: int = 0
    hostiles_destroyed: int = 0
    faction_event_cooldown: int = 0

    # Mature / Grimdark (18+) Mode: Crew Loyalty, Mutiny/Sanity, and Black Market Tech (ON by default)
    mature_mode: bool = True
    crew_loyalty: int = 75
    stim_crash_turns: int = 0
    black_market_tech: list[str] = field(default_factory=list)

    @classmethod
    def from_preflight(
        cls,
        ship_class_id: str,
        sector_id: str,
        language: LanguageCode,
        ship_name: str = "",
        free_play: bool = False,
        custom_story: str = "",
        crew_profiles: dict[str, dict[str, Any]] | None = None,
        mature_mode: bool = True,
    ) -> "ShipState":
        spec = SHIP_CLASSES.get(ship_class_id, SHIP_CLASSES["horizon"])
        sector_entry = next(
            (s for s in MISSION_SECTORS if s["id"] == sector_id),
            MISSION_SECTORS[0],
        )
        resolved_sid = str(sector_entry["id"])
        sector_label = sector_display_name(sector_entry, language)
        resolved_name = ship_name.strip() or spec.default_ship_name
        clean_story = custom_story.strip()
        if free_play:
            chapter_init = (
                "FREIES SPIEL // EIGENE STORY"
                if language == "DE"
                else ("GRA SWOBODNA // WŁASNA HISTORIA" if language == "PL" else "FREE PLAY // CUSTOM STORY")
            )
        else:
            chapter_init = (
                "AKT 1 // DAS SIGNAL"
                if language == "DE"
                else ("AKT 1 // SYGNAŁ" if language == "PL" else "ACT 1 // THE SIGNAL")
            )
        profiles = normalize_crew_profiles(crew_profiles, None, language=language)
        names = {role: str(profiles[role]["name"]) for role in ("AI", "ENGINEERING", "NAV")}

        return cls(
            ship_name=resolved_name,
            ship_class_id=spec.class_id,
            ship_class_label=spec.display_name(language),
            sector=sector_label,
            language=language,
            hull=spec.max_hull,
            max_hull=spec.max_hull,
            energy=spec.start_energy,
            fuel=spec.start_fuel,
            alert_level="GREEN",
            sensor_range=spec.sensor_range,
            energy_cost_mult=spec.energy_cost_mult,
            anomaly_bonus=spec.anomaly_bonus,
            power_shields=34,
            power_sensors=33,
            power_engines=33,
            subsystems={k: "NOMINAL" for k in SUBSYSTEM_KEYS},
            crew_stress=10,
            salvage=15,
            upgrades=[],
            artifacts=[],
            free_play=free_play,
            custom_story=clean_story,
            episode=1,
            turn_count=0,
            total_turns=0,
            crises_averted=0,
            signals_decoded=0,
            story_act=1,
            story_chapter=chapter_init,
            episode_title="",
            act_titles=[],
            act_beats=[],
            story_flags=[],
            memory_facts=[],
            reputation={"FLEET": 0, "SYNDICATE": 0, "SCIENCE": 0},
            crew_names=names,
            crew_profiles=profiles,
            sector_id=resolved_sid,
            sectors_visited=[resolved_sid],
            radar_contacts=default_contacts_for_sector(resolved_sid, language),
            locked_target="",
            log_history=[],
            mature_mode=bool(mature_mode),
        )

    def set_power_routing(self, shields: int, sensors: int, engines: int) -> None:
        """Normalize power routing to sum to 100%."""
        total = max(1, shields + sensors + engines)
        s = int(round((shields / total) * 100))
        n = int(round((sensors / total) * 100))
        e = max(0, 100 - s - n)
        self.power_shields = max(0, min(100, s))
        self.power_sensors = max(0, min(100, n))
        self.power_engines = max(0, min(100, e))

    def effective_sensor_range(self) -> float:
        bonus = 0.30 if self.power_sensors >= 45 else (-0.15 if self.power_sensors < 20 else 0.0)
        penalty = 0.0
        if self.subsystems.get("SENSORS") == "DAMAGED":
            penalty = 0.35
        elif self.subsystems.get("SENSORS") == "OFFLINE":
            penalty = 0.70
        return max(0.25, round(self.sensor_range + bonus - penalty, 2))

    def current_sector_danger(self) -> int:
        """Return danger rating (1..3) of the active sector."""
        sec = next((s for s in MISSION_SECTORS if s["id"] == self.sector_id), MISSION_SECTORS[0])
        return max(1, min(3, int(sec.get("danger", 1))))

    def apply_delta(
        self,
        state_delta: dict[str, Any],
        log_summary: str,
        mission_progress: int | None = None,
        episode_status: str = "",
    ) -> None:
        """Apply telemetry deltas (with power-routing, sector danger, evasive shield & upgrade modifiers)."""
        hull_delta = int(state_delta.get("hull", 0) or 0)
        energy_delta = int(state_delta.get("energy", 0) or 0)
        fuel_delta = int(state_delta.get("fuel", 0) or 0)

        new_alert = str(state_delta.get("alert_level", self.alert_level)).upper()
        if new_alert not in ("GREEN", "YELLOW", "RED"):
            new_alert = self.alert_level

        # Sector Danger Pressure: ★★ and ★★★ sectors inflict real environmental/combat hazard under RED alert
        danger = self.current_sector_danger()
        if hull_delta == 0 and new_alert == "RED" and danger >= 2 and self.turn_count >= 1 and not self.silent_running:
            hull_delta = -4 if danger == 2 else -8

        # Evasive Burn tactical ability negates the next incoming hull impact
        if hull_delta < 0 and self.evasive_shield_active:
            hull_delta = 0
            self.evasive_shield_active = False

        # Power routing & upgrades: shields mitigate hull damage; engines save fuel
        if hull_delta < 0:
            mult = 1.0
            if self.power_shields >= 45:
                mult *= 0.55
            if "SHIELD_CAPACITOR" in self.upgrades:
                mult *= 0.80
            if self.subsystems.get("SHIELDS") == "OFFLINE":
                mult *= 1.35
            hull_delta = min(-1, int(round(hull_delta * mult)))
        if fuel_delta < 0 and self.power_engines >= 45:
            fuel_delta = min(-1, int(round(fuel_delta * 0.70)))

        if energy_delta < 0:
            draw_mult = self.energy_cost_mult
            if self.subsystems.get("WARP_CORE") == "DAMAGED":
                draw_mult *= 1.25
            if self.silent_running:
                draw_mult *= 0.50
            if "LIMITER_BYPASS" in self.black_market_tech:
                draw_mult *= 0.90
            energy_delta = int(round(energy_delta * draw_mult))

        self.hull = max(0, min(self.max_hull, self.hull + hull_delta))
        self.energy = max(0, min(100, self.energy + energy_delta))
        self.fuel = max(0, min(100, self.fuel + fuel_delta))

        # Subsystem degradation on heavy hits, or repair on hull recovery
        if hull_delta <= -7:
            nominal = [k for k, v in self.subsystems.items() if v == "NOMINAL"]
            damaged = [k for k, v in self.subsystems.items() if v == "DAMAGED"]
            if nominal:
                self.subsystems[random.choice(nominal)] = "DAMAGED"
            elif damaged and self.hull <= int(self.max_hull * 0.35):
                self.subsystems[random.choice(damaged)] = "OFFLINE"
        elif hull_delta >= 5:
            for k in SUBSYSTEM_KEYS:
                if self.subsystems.get(k) in ("DAMAGED", "OFFLINE"):
                    self.subsystems[k] = "NOMINAL"
                    break

        new_alert = str(state_delta.get("alert_level", self.alert_level)).upper()
        if new_alert in ("GREEN", "YELLOW", "RED"):
            if self.silent_running and new_alert == "RED":
                new_alert = "YELLOW"
            self.alert_level = new_alert  # type: ignore[assignment]

        if self.hull <= int(self.max_hull * 0.25) and self.hull > 0:
            self.alert_level = "RED"

        self.turn_count += 1
        self.total_turns += 1

        # Tick down tactical ability & away-team cooldowns
        for ak in list(self.ability_cooldowns.keys()):
            if self.ability_cooldowns[ak] > 0:
                self.ability_cooldowns[ak] -= 1
        if self.away_team_cooldown > 0:
            self.away_team_cooldown -= 1

        # Update crew stress & salvage rewards
        stress_delta = 0
        if hull_delta < 0:
            stress_delta += 14
        elif self.alert_level == "RED":
            stress_delta += 6
        elif self.alert_level == "GREEN":
            stress_delta -= 8
        if self.subsystems.get("LIFE_SUPPORT") != "NOMINAL":
            stress_delta += 5
        if self.energy <= 25 or self.fuel <= 25:
            stress_delta += 5
        if "MED_BAY" in self.upgrades:
            stress_delta = int(round(stress_delta * 0.65)) - (3 if stress_delta <= 0 else 0)
        self.crew_stress = max(0, min(100, self.crew_stress + stress_delta))

        # Award salvage for exploration/scans/survival
        base_salvage = 6 if self.alert_level in ("YELLOW", "RED") else 4
        if "MINING_DRONES" in self.upgrades:
            base_salvage = int(round(base_salvage * 1.5))
        self.salvage += base_salvage

        # Dynamic mission progress & episode status
        if self.free_play:
            self.story_chapter = (
                f"FREIES SPIEL // ZUG {self.turn_count:02d}"
                if self.language == "DE"
                else f"FREE PLAY // TURN {self.turn_count:02d}"
            )
        else:
            self.advance_mission_progress(
                amount=12,
                explicit_progress=mission_progress,
                episode_status=episode_status,
            )

        clean_summary = (log_summary or "").strip()
        if clean_summary:
            self.log_history.append(f"[T+{self.turn_count:02d}] {clean_summary}")
            self.log_history = self.log_history[-6:]

        self.update_crew_moods(hull_delta=hull_delta)

    def crew_mood_label(self, role: str) -> str:
        """Return localized mood string for a bridge officer (DE / EN / PL)."""
        prof = self.crew_profiles.get(role.upper(), {})
        code = str(prof.get("mood", "FOCUSED")).upper()
        return mood_display_label(code, self.language)

    def update_crew_moods(
        self,
        *,
        hull_delta: int = 0,
        destroyed_hostile: bool = False,
        victory: bool = False,
        hacked: bool = False,
    ) -> None:
        """Dynamically evolve each officer's live mood based on combat, damage, stress, and alignment."""
        if not self.crew_profiles:
            self.crew_profiles = normalize_crew_profiles(None, self.crew_names, language=self.language)
        for role in ("AI", "ENGINEERING", "NAV"):
            prof = self.crew_profiles.get(role)
            if not isinstance(prof, dict):
                continue
            gender = str(prof.get("gender", "HUMAN")).upper()
            align = str(prof.get("alignment", "PRAGMATIC")).upper()
            is_droid = gender == "DROID" or role == "AI"

            if destroyed_hostile or victory:
                if align == "DARK":
                    prof["mood"] = "BLOODTHIRSTY" if destroyed_hostile else "AMUSED"
                elif is_droid:
                    prof["mood"] = "OVERCLOCKED" if destroyed_hostile else "OPTIMAL"
                else:
                    prof["mood"] = "EUPHORIC" if victory else "CONFIDENT"
            elif hacked:
                if align == "DARK":
                    prof["mood"] = "AMUSED"
                elif is_droid:
                    prof["mood"] = "OPTIMAL"
                else:
                    prof["mood"] = "CONFIDENT"
            elif hull_delta <= -6:
                if align == "DARK":
                    prof["mood"] = "VENGEFUL" if role != "AI" else "COLD"
                elif is_droid:
                    prof["mood"] = "LOGIC_ALERT"
                elif role == "ENGINEERING":
                    prof["mood"] = "FURIOUS"
                else:
                    prof["mood"] = "ALARMED"
            elif hull_delta < 0:
                if align == "DARK":
                    prof["mood"] = "BLOODTHIRSTY" if role != "AI" else "COLD"
                elif is_droid:
                    prof["mood"] = "OVERCLOCKED"
                elif role == "ENGINEERING":
                    prof["mood"] = "FRUSTRATED"
                else:
                    prof["mood"] = "TENSE"
            elif self.crew_stress >= 68:
                if align == "DARK":
                    prof["mood"] = "UNHINGED"
                elif is_droid:
                    prof["mood"] = "LOGIC_ALERT"
                else:
                    prof["mood"] = "IRRITABLE" if role == "ENGINEERING" else "EXHAUSTED"
            elif self.alert_level == "RED":
                if align == "DARK":
                    prof["mood"] = "BLOODTHIRSTY"
                elif is_droid:
                    prof["mood"] = "OVERCLOCKED"
                else:
                    prof["mood"] = "TENSE"
            elif self.silent_running:
                prof["mood"] = "COLD" if align == "DARK" else ("ANALYTICAL" if is_droid else "FOCUSED")
            elif self.alert_level == "YELLOW":
                if align == "DARK":
                    prof["mood"] = "RESTLESS"
                elif is_droid:
                    prof["mood"] = "ANALYTICAL"
                else:
                    prof["mood"] = "FOCUSED"
            else:
                if align == "DARK":
                    prof["mood"] = random.choice(["RESTLESS", "SUSPICIOUS", "COLD"])
                elif is_droid:
                    prof["mood"] = "OPTIMAL"
                else:
                    prof["mood"] = "CURIOUS" if align == "HEROIC" else "CALM"

    def advance_mission_progress(
        self,
        amount: int = 0,
        explicit_progress: int | None = None,
        episode_status: str = "",
        allow_act_step: bool = True,
    ) -> None:
        """Advance dynamic mission progress (0..100) and synchronize active story act."""
        if self.free_play:
            return
        if amount > 0:
            self.mission_progress = min(100, self.mission_progress + amount)
        if explicit_progress is not None and explicit_progress > self.mission_progress:
            # Cap single-turn jumps so episode flows smoothly through every act
            capped = min(100, max(self.mission_progress, min(explicit_progress, self.mission_progress + 18)))
            self.mission_progress = capped
        st_up = str(episode_status or "").upper().strip()
        if st_up == "VICTORY" and self.turn_count >= 5:
            self.episode_status = "VICTORY"
            self.mission_progress = 100
        elif st_up == "FAILED" and self.is_destroyed_or_stranded():
            self.episode_status = "FAILED"
        elif self.mission_progress >= 100 or self.turn_count >= 9:
            self.mission_progress = 100
            self.episode_status = "VICTORY"

        # Synchronize 5-Act arc smoothly (at most +1 act per turn so Act 2/3/4 are never skipped)
        if allow_act_step:
            act_from_prog = min(5, 1 + (self.mission_progress // 20))
            act_from_turn = min(5, 1 + (self.turn_count // 2))
            target_act = min(5, max(act_from_prog, act_from_turn))
            if self.episode_status == "VICTORY":
                self.story_act = 5
            elif target_act > self.story_act:
                self.story_act = min(5, self.story_act + 1)
            self.story_chapter = f"EP{self.episode:02d} // {self.current_act_title()}"

    def is_episode_complete(self) -> bool:
        """Return True when the active sector episode has reached victory/completion."""
        if self.free_play or self.is_destroyed_or_stranded():
            return False
        return (
            self.episode_status == "VICTORY"
            or self.mission_progress >= 100
            or (self.story_act >= 5 and self.turn_count >= 9)
        )

    def complete_current_episode(self) -> dict[str, Any]:
        """Award episode completion rewards and campaign fragment once per episode."""
        if self.episode_rewarded:
            return {
                "already_rewarded": True,
                "salvage_bonus": 0,
                "stress_relief": 0,
                "fragment_gained": False,
                "campaign_victory": self.campaign_victory,
            }
        self.episode_rewarded = True
        self.episode_status = "VICTORY"
        self.mission_progress = 100
        salvage_bonus = 15
        self.salvage += salvage_bonus
        self.crew_stress = max(0, self.crew_stress - 15)
        self.reputation["FLEET"] = self.reputation.get("FLEET", 0) + 1
        leveled, new_lvl = self.award_crew_xp(35)

        fragment_gained = False
        if self.sector_id not in self.sectors_completed:
            self.sectors_completed.append(self.sector_id)
            self.campaign_fragments += 1
            fragment_gained = True
            if self.campaign_fragments >= self.campaign_target_fragments:
                self.campaign_victory = True

        return {
            "already_rewarded": False,
            "salvage_bonus": salvage_bonus,
            "stress_relief": 15,
            "fragment_gained": fragment_gained,
            "campaign_victory": self.campaign_victory,
        }

    def current_act_title(self) -> str:
        """Return the dynamic AI act title for the current act (1..5), or a localized fallback."""
        idx = max(0, min(4, self.story_act - 1))
        if idx < len(self.act_titles) and self.act_titles[idx].strip():
            return self.act_titles[idx].strip()
        fallback_de = {
            1: "AKT 1 // DAS SIGNAL",
            2: "AKT 2 // DIE ANOMALIE",
            3: "AKT 3 // DER KONTAKT",
            4: "AKT 4 // DIE ESKALATION",
            5: "AKT 5 // DAS FINALE",
        }
        fallback_en = {
            1: "ACT 1 // THE SIGNAL",
            2: "ACT 2 // THE ANOMALY",
            3: "ACT 3 // FIRST CONTACT",
            4: "ACT 4 // ESCALATION",
            5: "ACT 5 // THE FINALE",
        }
        table = fallback_de if self.language == "DE" else fallback_en
        return table.get(self.story_act, table[5])

    def current_act_beat(self) -> str:
        """Return the dynamic AI dramatic objective for the current act (1..5)."""
        idx = max(0, min(4, self.story_act - 1))
        if idx < len(self.act_beats) and self.act_beats[idx].strip():
            return self.act_beats[idx].strip()
        return ""

    def update_current_act(self, new_title: str, new_objective: str) -> bool:
        """Dynamically rewrite the active act's title and/or objective when the Captain pivots the story."""
        if self.free_play:
            return False
        clean_t = " ".join(str(new_title or "").split()).strip().upper()
        clean_o = " ".join(str(new_objective or "").split()).strip()
        if not clean_t and not clean_o:
            return False

        de = self.language == "DE"
        prefix_word = "AKT" if de else "ACT"
        while len(self.act_titles) < 5:
            n = len(self.act_titles) + 1
            self.act_titles.append(f"{prefix_word} {n} // PHASE {n}")
        while len(self.act_beats) < 5:
            self.act_beats.append("")

        idx = max(0, min(4, self.story_act - 1))
        changed = False
        if clean_t:
            for pfx in (
                f"AKT {idx + 1}",
                f"ACT {idx + 1}",
                f"AKT{idx + 1}",
                f"ACT{idx + 1}",
                "AKT",
                "ACT",
            ):
                if clean_t.startswith(pfx):
                    clean_t = clean_t[len(pfx) :].lstrip(" 0123456789/:-–—")
            if clean_t:
                formatted = f"{prefix_word} {idx + 1} // {clean_t[:42]}"
                if self.act_titles[idx] != formatted:
                    self.act_titles[idx] = formatted
                    changed = True

        if clean_o and self.act_beats[idx] != clean_o[:160]:
            self.act_beats[idx] = clean_o[:160]
            changed = True

        if changed:
            self.story_chapter = f"EP{self.episode:02d} // {self.current_act_title()}"
        return changed

    def apply_episode_blueprint(self, blueprint: dict[str, Any]) -> None:
        """Apply a dynamically generated AI Episode Blueprint (title, premise, 5 acts, radar contacts)."""
        if not blueprint or not isinstance(blueprint, dict):
            return
        de = self.language == "DE"
        ep_title = str(blueprint.get("episode_title", "")).strip()
        if ep_title:
            self.episode_title = ep_title
        premise = str(blueprint.get("premise", "")).strip()
        if premise:
            self.custom_story = premise

        raw_acts = blueprint.get("acts") or []
        titles: list[str] = []
        beats: list[str] = []
        prefix_word = "AKT" if de else "ACT"
        for i in range(5):
            item = raw_acts[i] if i < len(raw_acts) and isinstance(raw_acts[i], dict) else {}
            raw_t = str(item.get("title", "")).strip().upper()
            # Strip existing 'AKT X //' or 'ACT X:' if LLM included it
            for pfx in (f"AKT {i + 1}", f"ACT {i + 1}", f"AKT{i + 1}", f"ACT{i + 1}"):
                if raw_t.startswith(pfx):
                    raw_t = raw_t[len(pfx):].lstrip(" /:-–—")
            if not raw_t:
                raw_t = f"PHASE {i + 1}"
            titles.append(f"{prefix_word} {i + 1} // {raw_t}")
            beats.append(str(item.get("objective", "")).strip())

        if len(titles) == 5:
            self.act_titles = titles
            self.act_beats = beats

        raw_contacts = blueprint.get("contacts") or []
        if isinstance(raw_contacts, list) and raw_contacts:
            built_contacts: list[dict[str, Any]] = []
            default_angles = (42.0, 155.0, 275.0, 320.0)
            default_dists = (0.46, 0.66, 0.76, 0.54)
            for idx, rc in enumerate(raw_contacts[:4]):
                if not isinstance(rc, dict):
                    continue
                kind = str(rc.get("kind", "ANOMALY")).upper().strip()
                if kind not in ("ANOMALY", "SHIP", "BEACON", "POD", "HAZARD"):
                    kind = "ANOMALY"
                deg = float(rc.get("deg", default_angles[idx % len(default_angles)])) % 360.0
                dist = max(0.24, min(0.88, float(rc.get("dist", default_dists[idx % len(default_dists)]))))
                raw_lbl = str(rc.get("label", "")).strip() or f"{kind}-{idx + 1}"
                if "(" not in raw_lbl:
                    raw_lbl = f"{raw_lbl} ({int(round(deg)):03d}°)"
                danger = self.current_sector_danger()
                built_contacts.append(
                    _ensure_contact_combat_stats(
                        {
                            "id": f"ep{self.episode}_c{idx + 1}",
                            "kind": kind,
                            "dist": round(dist, 2),
                            "deg": round(deg, 1),
                            "label": raw_lbl,
                            "hostile": bool(rc.get("hostile", False)),
                        },
                        danger=danger,
                    )
                )
            if built_contacts:
                self.radar_contacts = built_contacts
                self.locked_target = ""

        if not self.free_play:
            self.story_chapter = f"EP{self.episode:02d} // {self.current_act_title()}"

    def add_memory_fact(self, fact: str) -> None:
        """Persist a concise long-term campaign fact with case/punctuation deduplication."""
        clean = " ".join(str(fact).split()).strip()
        if not clean:
            return
        norm_new = "".join(ch for ch in clean.lower() if ch.isalnum() or ch.isspace()).split()
        set_new = set(norm_new)
        if not set_new:
            return
        for existing in self.memory_facts:
            norm_ex = "".join(ch for ch in existing.lower() if ch.isalnum() or ch.isspace()).split()
            set_ex = set(norm_ex)
            if not set_ex:
                continue
            overlap = len(set_new & set_ex) / max(1, min(len(set_new), len(set_ex)))
            if overlap >= 0.72:
                return
        self.memory_facts.append(clean[:140])
        self.memory_facts = self.memory_facts[-14:]

    def update_radar_from_scene(
        self,
        scene_text: str,
        alert_level: str,
        explicit_contact: dict[str, Any] | None = None,
    ) -> None:
        """Move active contacts dynamically and spawn/resolve blips from the story."""
        if not self.radar_contacts:
            self.radar_contacts = default_contacts_for_sector(self.sector_id, self.language)

        # Drift existing contacts subtly; hostile ships close distance at RED alert
        updated: list[dict[str, Any]] = []
        for c in self.radar_contacts:
            item = dict(c)
            deg = (float(item.get("deg", 0.0)) + random.uniform(-6.0, 6.0)) % 360.0
            dist = float(item.get("dist", 0.5))
            if item.get("hostile") or (alert_level == "RED" and item.get("kind") in ("SHIP", "ANOMALY")):
                dist = max(0.18, dist - random.uniform(0.04, 0.09))
            else:
                dist = max(0.22, min(0.92, dist + random.uniform(-0.04, 0.04)))
            item["deg"] = round(deg, 1)
            item["dist"] = round(dist, 2)
            updated.append(item)

        if explicit_contact and explicit_contact.get("label"):
            lbl = str(explicit_contact["label"]).strip()
            updated = [c for c in updated if c.get("label") != lbl]
            updated.append(explicit_contact)
        else:
            low = scene_text.lower()
            de = self.language == "DE"
            if any(k in low for k in ("pirat", "feind", "korvette", "jäger", "hostile", "raider")) and not any(
                c.get("hostile") for c in updated
            ):
                updated.append(
                    {
                        "id": f"dyn_{self.total_turns}",
                        "kind": "SHIP",
                        "dist": 0.78,
                        "deg": round(random.uniform(20, 340), 1),
                        "label": "Feindkontakt auf Abfangkurs" if de else "Hostile Intercept Vector",
                        "hostile": True,
                    }
                )
            elif any(k in low for k in ("rettungskapsel", "überleb", "escape pod", "notruf", "distress")) and not any(
                c.get("kind") == "POD" for c in updated
            ):
                updated.append(
                    {
                        "id": f"dyn_{self.total_turns}",
                        "kind": "POD",
                        "dist": 0.62,
                        "deg": round(random.uniform(20, 340), 1),
                        "label": "Treibende Rettungskapsel" if de else "Drifting Escape Pod",
                        "hostile": False,
                    }
                )
            elif any(k in low for k in ("zerstört", "vernichtet", "neutralisiert", "abgewehrt", "destroyed", "neutralized")):
                updated = [c for c in updated if not c.get("hostile")]
                if self.locked_target and all(c.get("label") != self.locked_target for c in updated):
                    self.locked_target = ""

        self.radar_contacts = updated[:5]

    def repair_subsystem(self, key: str, energy_cost: int = 12, salvage_cost: int = 8) -> tuple[bool, str]:
        """Perform emergency bridge field repair on a damaged/offline subsystem."""
        key_up = key.upper().strip()
        cur = self.subsystems.get(key_up, "NOMINAL")
        if cur == "NOMINAL":
            return False, "NOMINAL"
        if self.salvage >= salvage_cost:
            self.salvage -= salvage_cost
        elif self.energy >= energy_cost:
            self.energy = max(0, self.energy - energy_cost)
        else:
            return False, "INSUFFICIENT"
        new_status = "DAMAGED" if cur == "OFFLINE" else "NOMINAL"
        self.subsystems[key_up] = new_status
        return True, new_status

    def crew_level(self) -> int:
        """Officer rank level (1..3) based on accumulated crew XP."""
        if self.crew_xp >= 150:
            return 3
        if self.crew_xp >= 60:
            return 2
        return 1

    def crew_rank_title(self) -> str:
        lvl = self.crew_level()
        if lvl >= 3:
            return "COMMANDER (LV.3)"
        if lvl == 2:
            return "LT. CMDR (LV.2)"
        return "LIEUTENANT (LV.1)"

    def ability_cooldown_turns(self) -> int:
        """Cooldown duration shrinks as crew levels up: 4 -> 3 -> 2 turns."""
        return max(2, 5 - self.crew_level())

    def award_crew_xp(self, amount: int) -> tuple[bool, int]:
        """Grant Crew XP and report whether the bridge officers leveled up."""
        old_lvl = self.crew_level()
        self.crew_xp = max(0, self.crew_xp + max(0, int(amount)))
        new_lvl = self.crew_level()
        return new_lvl > old_lvl, new_lvl

    def toggle_silent_running(self, force_state: bool | None = None) -> tuple[bool, str]:
        """Toggle Stealth / Silent Running mode (-50% reactor draw, suppresses RED alert, locks weapons)."""
        de = self.language == "DE"
        new_state = (not self.silent_running) if force_state is None else bool(force_state)
        self.silent_running = new_state
        if new_state:
            if self.alert_level == "RED":
                self.alert_level = "YELLOW"
            return True, (
                "SILENT RUNNING AKTIV: Reaktorverbrauch -50%, Signatur minimiert (Waffen/Scans gesperrt)."
                if de
                else "SILENT RUNNING ACTIVE: Reactor draw -50%, emissions masked (Weapons/Scans locked)."
            )
        return False, (
            "SILENT RUNNING BEENDET: Volle Waffen-, Schild- und Sensorleistung wieder online."
            if de
            else "SILENT RUNNING DISENGAGED: Full weapons, shields, and sensor arrays back online."
        )

    def fire_weapon_at_target(self, target_label: str, weapon: str = "PHASER") -> dict[str, Any]:
        """Fire PHASER or QUANTUM TORPEDO at a contact, updating target shield/hull HP."""
        de = self.language == "DE"
        wpn = weapon.upper().strip()
        if self.silent_running:
            return {
                "ok": False,
                "reason": (
                    "Waffen im SILENT RUNNING gesperrt — Tarnmodus zuerst deaktivieren!"
                    if de
                    else "Weapons locked in SILENT RUNNING — disengage stealth first!"
                ),
            }
        # Resolve target contact
        idx = -1
        for i, c in enumerate(self.radar_contacts):
            if str(c.get("label", "")) == target_label:
                idx = i
                break
        if idx < 0:
            for i, c in enumerate(self.radar_contacts):
                if c.get("hostile") or str(c.get("kind", "")).upper() in ("SHIP", "HAZARD"):
                    idx = i
                    break
        if idx < 0:
            return {
                "ok": False,
                "reason": (
                    "Kein gültiges Gefechtsziel auf dem Radar erfasst."
                    if de
                    else "No valid combat target locked on tactical radar."
                ),
            }

        c = _ensure_contact_combat_stats(self.radar_contacts[idx], danger=self.current_sector_danger())
        if "max_hp" not in c:
            c["max_hp"] = 60
            c["hp"] = 60
            c["max_shield"] = 30
            c["shield"] = 30
        self.radar_contacts[idx] = c
        lbl = str(c.get("label", target_label))

        if wpn == "TORPEDO":
            if self.torpedoes <= 0:
                return {
                    "ok": False,
                    "reason": (
                        "Torpedo-Magazin leer! Im Depot (STAR MAP) nachkaufen."
                        if de
                        else "Torpedo bay empty! Reload at Field Depot in STAR MAP."
                    ),
                }
            self.torpedoes -= 1
            raw_dmg = 75 if int(c.get("shield", 0)) <= 0 else 55
            if "BIOPHAGE_TORPEDO" in self.black_market_tech:
                raw_dmg += 35
        else:
            if self.energy < 4:
                return {
                    "ok": False,
                    "reason": (
                        "Zu wenig Reaktorenergie für Phaser-Salve (<4%)."
                        if de
                        else "Insufficient reactor energy for phaser volley (<4%)."
                    ),
                }
            self.energy = max(0, self.energy - 4)
            raw_dmg = 45 if "LIMITER_BYPASS" in self.black_market_tech else 36

        shd = int(c.get("shield", 0))
        hp = int(c.get("hp", 60))
        if shd > 0:
            shd_hit = min(shd, raw_dmg)
            shd -= shd_hit
            overflow = max(0, raw_dmg - shd_hit)
            hp = max(0, hp - overflow - (10 if wpn == "PHASER" else 18))
        else:
            hp = max(0, hp - raw_dmg)
        c["shield"] = shd
        c["hp"] = hp

        destroyed = hp <= 0
        leveled = False
        new_lvl = self.crew_level()
        if destroyed:
            self.radar_contacts.pop(idx)
            if self.locked_target == lbl:
                self.locked_target = ""
            self.hostiles_destroyed += 1
            self.salvage += 22
            self.reputation["FLEET"] = self.reputation.get("FLEET", 0) + 1
            self.advance_mission_progress(amount=20, allow_act_step=False)
            leveled, new_lvl = self.award_crew_xp(25)
            # Killing hostiles boosts loyalty (especially for DARK crew!)
            dark_cnt = sum(1 for p in self.crew_profiles.values() if p.get("alignment") == "DARK")
            self.crew_loyalty = min(100, self.crew_loyalty + 4 + dark_cnt * 3)
            self.update_crew_moods(destroyed_hostile=True)
            msg = (
                f"★ ZIEL ZERSTÖRT: '{lbl}' durch {wpn} ausgeschaltet! (+22 Salvage, +20% Fortschritt, +25 XP)"
                if de
                else f"★ TARGET DESTROYED: '{lbl}' eliminated by {wpn}! (+22 Salvage, +20% Progress, +25 XP)"
            )
        else:
            leveled, new_lvl = self.award_crew_xp(8)
            msg = (
                f"{wpn}-TREFFER auf '{lbl}': Ziel-Schilde {shd}/{c['max_shield']} | Ziel-Hülle {hp}/{c['max_hp']}"
                if de
                else f"{wpn} HIT on '{lbl}': Target Shields {shd}/{c['max_shield']} | Target Hull {hp}/{c['max_hp']}"
            )
        return {
            "ok": True,
            "target": lbl,
            "weapon": wpn,
            "destroyed": destroyed,
            "shield": shd,
            "hp": hp,
            "leveled_up": leveled,
            "new_level": new_lvl,
            "summary": msg,
        }

    def hack_target_shields(self, target_label: str) -> dict[str, Any]:
        """Apply successful cyber-breach minigame effects: strip target shields + salvage + rep + XP."""
        de = self.language == "DE"
        lbl = target_label
        shield_stripped = False
        for i, c in enumerate(self.radar_contacts):
            if str(c.get("label", "")) == target_label or (not target_label and c.get("max_shield", 0) > 0):
                lbl = str(c.get("label", target_label))
                if int(c.get("shield", 0)) > 0:
                    c["shield"] = 0
                    shield_stripped = True
                break
        self.salvage += 14
        self.reputation["SCIENCE"] = self.reputation.get("SCIENCE", 0) + 1
        self.reputation["SYNDICATE"] = self.reputation.get("SYNDICATE", 0) + 1
        self.advance_mission_progress(amount=15, allow_act_step=False)
        leveled, new_lvl = self.award_crew_xp(20)
        self.update_crew_moods(hacked=True)
        shd_note = (
            " — ZIEL-SCHILDE OFFLINE!"
            if (shield_stripped and de)
            else (" — TARGET SHIELDS OFFLINE!" if shield_stripped else "")
        )
        msg = (
            f"CYBER-BREACH ERFOLGREICH bei '{lbl}'{shd_note} (+14 Salvage, +15% Fortschritt, +1 SCI/SYN, +20 XP)"
            if de
            else f"CYBER-BREACH SUCCEEDED on '{lbl}'{shd_note} (+14 Salvage, +15% Progress, +1 SCI/SYN, +20 XP)"
        )
        return {
            "ok": True,
            "target": lbl,
            "shield_stripped": shield_stripped,
            "leveled_up": leveled,
            "new_level": new_lvl,
            "summary": msg,
        }

    def auto_hangar_maintenance(self) -> list[str]:
        """Automatically invest excess salvage during endless AUTO-STORY sector jumps."""
        de = self.language == "DE"
        actions: list[str] = []
        if self.hull < int(self.max_hull * 0.75) and self.buy_resupply("PATCH_HULL"):
            actions.append("Hüllen-Patch (+25)" if de else "Hull Patch (+25)")
        if self.fuel < 55 and self.buy_resupply("FUEL_CELLS"):
            actions.append("Deuterium (+25%)" if de else "Fuel Cells (+25%)")
        if self.crew_stress > 55 and self.buy_resupply("STRESS_RELIEF"):
            actions.append("Crew-Pause (-25% Stress)" if de else "Crew R&R (-25% Stress)")
        if self.torpedoes < 2 and self.buy_resupply("TORPEDO_PACK"):
            actions.append("Torpedos (+2)" if de else "Torpedoes (+2)")
        for uid in UPGRADE_SPECS:
            if uid not in self.upgrades and self.salvage >= self.upgrade_cost(uid) + 12:
                if self.apply_upgrade(uid):
                    lbl = str(UPGRADE_SPECS[uid]["de" if de else "en"])
                    actions.append(f"Upgrade: {lbl}")
                    break
        return actions

    def resupply_cost(self, kind: str) -> int:
        """Compute salvage cost for resupply with FLEET reputation discounts."""
        base_map = {"PATCH_HULL": 12, "FUEL_CELLS": 10, "STRESS_RELIEF": 10, "TORPEDO_PACK": 14}
        base = base_map.get(kind, 10)
        fleet_rep = self.reputation.get("FLEET", 0)
        discount = max(-4, min(6, fleet_rep * 2))
        return max(4, base - discount)

    def upgrade_cost(self, upgrade_id: str) -> int:
        """Compute salvage cost for upgrades with SYNDICATE reputation discounts/surcharges."""
        spec = UPGRADE_SPECS.get(upgrade_id)
        if not spec:
            return 999
        base = int(spec["cost"])
        syn_rep = self.reputation.get("SYNDICATE", 0)
        if syn_rep > 0:
            mult = max(0.65, 1.0 - 0.10 * syn_rep)
        elif syn_rep < 0:
            mult = min(1.30, 1.0 + 0.10 * abs(syn_rep))
        else:
            mult = 1.0
        return max(8, int(round(base * mult)))

    def artifact_power_mult(self) -> float:
        """SCIENCE reputation amplifies alien artifact effects."""
        sci_rep = max(0, self.reputation.get("SCIENCE", 0))
        return 1.0 + min(0.60, 0.15 * sci_rep)

    def buy_resupply(self, kind: str) -> bool:
        """Trade salvage for emergency fuel, hull patch, crew R&R, or torpedoes (with FLEET discount)."""
        cost = self.resupply_cost(kind)
        if kind == "PATCH_HULL" and self.salvage >= cost and self.hull < self.max_hull:
            self.salvage -= cost
            self.hull = min(self.max_hull, self.hull + 25)
            return True
        if kind == "FUEL_CELLS" and self.salvage >= cost and self.fuel < 100:
            self.salvage -= cost
            self.fuel = min(100, self.fuel + 25)
            return True
        if kind == "STRESS_RELIEF" and self.salvage >= cost and (self.crew_stress > 0 or self.crew_loyalty < 100):
            self.salvage -= cost
            self.crew_stress = max(0, self.crew_stress - 25)
            self.crew_loyalty = min(100, self.crew_loyalty + 12)
            return True
        if kind == "TORPEDO_PACK" and self.salvage >= cost and self.torpedoes < self.max_torpedoes:
            self.salvage -= cost
            self.torpedoes = min(self.max_torpedoes, self.torpedoes + 2)
            return True
        return False

    def use_crew_ability(self, ability_id: str) -> tuple[bool, str]:
        """Trigger a bridge officer's active tactical cooldown ability (scaled by Crew Level 1..3)."""
        aid = ability_id.upper().strip()
        de = self.language == "DE"
        cd = int(self.ability_cooldowns.get(aid, 0))
        if cd > 0:
            return False, (
                f"{aid} lädt noch auf ({cd} Züge verbleibend)."
                if de
                else f"{aid} is still recharging ({cd} turns remaining)."
            )
        lvl = self.crew_level()
        cd_turns = self.ability_cooldown_turns()
        if aid == "OVERDRIVE":
            e_gain = 25 + (lvl - 1) * 5
            if "LIMITER_BYPASS" in self.black_market_tech:
                e_gain = int(round(e_gain * 1.25))
            self.energy = min(100, self.energy + e_gain)
            self.crew_stress = min(100, self.crew_stress + 12)
            if self.subsystems.get("SHIELDS") == "OFFLINE":
                self.subsystems["SHIELDS"] = "DAMAGED"
            elif self.subsystems.get("SHIELDS") == "DAMAGED":
                self.subsystems["SHIELDS"] = "NOMINAL"
            self.ability_cooldowns["OVERDRIVE"] = cd_turns
            self.award_crew_xp(10)
            eng = self.crew_names.get("ENGINEERING", "Chief Vance")
            return True, (
                f"OVERDRIVE ({eng}, LV.{lvl}): +{e_gain}% Reaktorenergie & Schild-Boost (+12% Stress)."
                if de
                else f"OVERDRIVE ({eng}, LV.{lvl}): +{e_gain}% Reactor Energy & Shield Boost (+12% Stress)."
            )
        if aid == "EVASIVE":
            if self.fuel < 10:
                return False, (
                    "EVASIVE BURN fehlgeschlagen: Mindestens 10% Treibstoff erforderlich."
                    if de
                    else "EVASIVE BURN failed: Requires at least 10% Deuterium Fuel."
                )
            self.fuel = max(0, self.fuel - 10)
            self.evasive_shield_active = True
            self.ability_cooldowns["EVASIVE"] = cd_turns
            self.award_crew_xp(10)
            nav = self.crew_names.get("NAV", "Lt. Sorel")
            return True, (
                f"EVASIVE BURN ({nav}, LV.{lvl}): -10% Fuel — Krise abgewendet & nächster Hüllentreffer wird ausgewichen!"
                if de
                else f"EVASIVE BURN ({nav}, LV.{lvl}): -10% Fuel — Crisis averted & next hull hit negated!"
            )
        if aid == "TACHYON":
            if self.silent_running:
                return False, (
                    "TACHYON SWEEP im SILENT RUNNING gesperrt — Tarnmodus zuerst deaktivieren!"
                    if de
                    else "TACHYON SWEEP locked in SILENT RUNNING — disengage stealth first!"
                )
            if self.energy < 6:
                return False, (
                    "TACHYON SWEEP fehlgeschlagen: Mindestens 6% Energie erforderlich."
                    if de
                    else "TACHYON SWEEP failed: Requires at least 6% Energy."
                )
            s_gain = 10 + (lvl - 1) * 4
            self.energy = max(0, self.energy - 6)
            self.salvage += s_gain
            self.reputation["SCIENCE"] = self.reputation.get("SCIENCE", 0) + 1
            self.advance_mission_progress(amount=12, allow_act_step=False)
            self.ability_cooldowns["TACHYON"] = cd_turns
            self.award_crew_xp(10)
            ai_name = self.crew_names.get("AI", "CORE-7")
            return True, (
                f"TACHYON SWEEP ({ai_name}, LV.{lvl}): -6% Energie — Schwachstellen enttarnt (+{s_gain} Salvage, +12% Fortschritt, +1 SCIENCE)."
                if de
                else f"TACHYON SWEEP ({ai_name}, LV.{lvl}): -6% Energy — Weaknesses exposed (+{s_gain} Salvage, +12% Progress, +1 SCIENCE)."
            )
        return False, f"Unknown ability: {aid}"

    def execute_away_team(self, target: str) -> dict[str, Any]:
        """Run a risky EVA Away Team expedition with cost, cooldown, and 3 possible tactical outcomes."""
        de = self.language == "DE"
        clean_target = target.strip() or self.sector
        if self.away_team_cooldown > 0:
            return {
                "ok": False,
                "reason": (
                    f"Außenteam-Shuttle wird vorbereitet (Cooldown: {self.away_team_cooldown} Züge)."
                    if de
                    else f"Away Team shuttle prepping (Cooldown: {self.away_team_cooldown} turns)."
                ),
            }
        if clean_target in self.away_team_used_targets:
            return {
                "ok": False,
                "reason": (
                    f"Ziel '{clean_target}' wurde bereits durchsucht — wähle ein anderes Radarziel."
                    if de
                    else f"Target '{clean_target}' was already searched — lock a different contact."
                ),
            }
        if self.fuel < 6 or self.energy < 5:
            return {
                "ok": False,
                "reason": (
                    "Außenteam-Start blockiert: Benötigt mind. 6% Fuel & 5% Energie."
                    if de
                    else "Away Team launch blocked: Requires at least 6% Fuel & 5% Energy."
                ),
            }

        self.fuel = max(0, self.fuel - 6)
        self.energy = max(0, self.energy - 5)
        self.away_team_cooldown = 2
        self.away_team_used_targets.append(clean_target)

        # Risk model: RED alert & high stress raise ambush risk; SCIENCE rep raises artifact chance
        sci_bonus = min(0.20, max(0, self.reputation.get("SCIENCE", 0)) * 0.06)
        ambush_risk = 0.16 + (0.14 if self.alert_level == "RED" else 0.0) + (0.08 if self.crew_stress >= 65 else 0.0)
        roll = random.random()

        if roll < ambush_risk:
            # Emergency Evacuation under Fire
            dmg = 0 if self.evasive_shield_active else 8
            if self.evasive_shield_active:
                self.evasive_shield_active = False
            self.hull = max(1, self.hull - dmg)
            self.crew_stress = min(100, self.crew_stress + 12)
            self.salvage += 10
            self.alert_level = "RED"
            self.advance_mission_progress(amount=10, allow_act_step=False)
            return {
                "ok": True,
                "outcome": "AMBUSH",
                "hull_lost": dmg,
                "salvage_gained": 10,
                "artifact_id": None,
                "summary": (
                    f"NOTFALL-EVAKUIERUNG bei '{clean_target}': Außenteam geriet unter Beschuss (-{dmg} Hülle, +12% Stress), rettete aber +10 Salvage!"
                    if de
                    else f"EMERGENCY EVAC at '{clean_target}': Away Team took fire (-{dmg} Hull, +12% Stress) but extracted +10 Salvage!"
                ),
            }
        if roll < ambush_risk + 0.48 + sci_bonus:
            # Artifact Recovery!
            aid = self.award_random_artifact()
            spec = ARTIFACT_SPECS.get(aid or "", {})
            aname = spec.get("de" if de else "en", str(aid))
            self.reputation["SCIENCE"] = self.reputation.get("SCIENCE", 0) + 1
            self.advance_mission_progress(amount=18, allow_act_step=False)
            return {
                "ok": True,
                "outcome": "ARTIFACT",
                "hull_lost": 0,
                "salvage_gained": 0,
                "artifact_id": aid,
                "artifact_name": aname,
                "summary": (
                    f"ARTEFAKT GEBORGEN bei '{clean_target}': {aname} (+18% Fortschritt, +1 SCIENCE)."
                    if de
                    else f"ARTIFACT RECOVERED at '{clean_target}': {aname} (+18% Progress, +1 SCIENCE)."
                ),
            }
        # Data Core & Salvage Cache
        self.salvage += 18
        self.reputation["SYNDICATE"] = self.reputation.get("SYNDICATE", 0) + 1
        self.advance_mission_progress(amount=15, allow_act_step=False)
        return {
            "ok": True,
            "outcome": "CACHE",
            "hull_lost": 0,
            "salvage_gained": 18,
            "artifact_id": None,
            "summary": (
                f"DATENKERN & BERGUNGSGUT bei '{clean_target}': +18 Salvage, +15% Fortschritt, +1 SYNDICATE."
                if de
                else f"DATA CORE & SALVAGE CACHE at '{clean_target}': +18 Salvage, +15% Progress, +1 SYNDICATE."
            ),
        }

    def jump_to_sector(
        self,
        sector_id: str,
        resupply: bool = True,
        new_premise: str = "",
        fuel_cost: int = 0,
        blueprint: dict[str, Any] | None = None,
    ) -> None:
        """Warp to a new sector and start the next episode."""
        sec = next((s for s in MISSION_SECTORS if s["id"] == sector_id), MISSION_SECTORS[0])
        self.sector_id = str(sec["id"])
        self.sector = str(sec["de"] if self.language == "DE" else sec["en"])
        if self.sector_id not in self.sectors_visited:
            self.sectors_visited.append(self.sector_id)
        self.episode += 1
        self.turn_count = 0
        self.story_act = 1
        self.mission_progress = 0
        self.episode_status = "ONGOING"
        self.episode_rewarded = False
        self.ability_cooldowns = {"OVERDRIVE": 0, "EVASIVE": 0, "TACHYON": 0}
        self.evasive_shield_active = False
        self.silent_running = False
        self.away_team_cooldown = 0
        self.away_team_used_targets = []
        if resupply:
            self.torpedoes = min(self.max_torpedoes, max(self.torpedoes, 3))
        self.episode_title = ""
        self.act_titles = []
        self.act_beats = []
        if new_premise.strip():
            self.custom_story = new_premise.strip()
        elif not self.free_play:
            self.custom_story = ""
        self.story_chapter = (
            f"EP{self.episode:02d} // AKT 1 // NEUER SEKTOR"
            if self.language == "DE"
            else f"EP{self.episode:02d} // ACT 1 // NEW SECTOR"
        )
        if fuel_cost > 0:
            self.fuel = max(0, self.fuel - fuel_cost)
        if resupply:
            self.hull = min(self.max_hull, self.hull + 25)
            self.energy = min(100, self.energy + 30)
            self.fuel = min(100, self.fuel + 25)
            for k in SUBSYSTEM_KEYS:
                if self.subsystems.get(k) == "OFFLINE":
                    self.subsystems[k] = "DAMAGED"
                elif self.subsystems.get(k) == "DAMAGED":
                    self.subsystems[k] = "NOMINAL"
        self.radar_contacts = default_contacts_for_sector(self.sector_id, self.language)
        self.locked_target = ""
        self.alert_level = "GREEN"
        if blueprint:
            self.apply_episode_blueprint(blueprint)

    def apply_upgrade(self, upgrade_id: str) -> bool:
        """Spend salvage to install a permanent ship upgrade (with SYNDICATE discount)."""
        spec = UPGRADE_SPECS.get(upgrade_id)
        if not spec:
            return False
        cost = self.upgrade_cost(upgrade_id)
        if self.salvage < cost or upgrade_id in self.upgrades:
            return False
        self.salvage -= cost
        self.upgrades.append(upgrade_id)
        if upgrade_id == "HULL_ARMOR":
            self.max_hull += 25
            self.hull = min(self.max_hull, self.hull + 25)
        elif upgrade_id == "TACHYON_SENSORS":
            self.sensor_range = round(self.sensor_range + 0.25, 2)
        elif upgrade_id == "REACTOR_COILS":
            self.energy_cost_mult = max(0.50, round(self.energy_cost_mult * 0.85, 2))
        elif upgrade_id == "MED_BAY":
            self.crew_stress = max(0, self.crew_stress - 20)
        return True

    def award_random_artifact(self) -> str | None:
        """Grant a rare alien artifact from an Away Team expedition if not all held."""
        available = [aid for aid in ARTIFACT_SPECS if aid not in self.artifacts]
        if not available:
            available = list(ARTIFACT_SPECS.keys())
        chosen = random.choice(available)
        if chosen not in self.artifacts:
            self.artifacts.append(chosen)
        return chosen

    def activate_artifact(self, artifact_id: str = "") -> tuple[bool, str]:
        """Consume an artifact from the cargo hold and trigger its special effect (boosted by SCIENCE rep)."""
        if not self.artifacts:
            return False, ""
        aid = artifact_id if artifact_id in self.artifacts else self.artifacts[0]
        self.artifacts.remove(aid)
        spec = ARTIFACT_SPECS.get(aid, {})
        label = spec.get("de" if self.language == "DE" else "en", aid)
        mult = self.artifact_power_mult()
        if aid == "CHRONO_COIL":
            self.hull = min(self.max_hull, self.hull + int(round(30 * mult)))
            self.crew_stress = max(0, self.crew_stress - int(round(15 * mult)))
        elif aid == "ARCHON_CORE":
            self.energy = min(100, self.energy + int(round(35 * mult)))
            self.fuel = min(100, self.fuel + int(round(20 * mult)))
        elif aid == "PHASE_CRYSTAL":
            for k in SUBSYSTEM_KEYS:
                self.subsystems[k] = "NOMINAL"
            self.alert_level = "GREEN"
            self.advance_mission_progress(amount=15, allow_act_step=False)
        elif aid == "VOID_RESONATOR":
            self.sensor_range = round(self.sensor_range + round(0.25 * mult, 2), 2)
            self.salvage += int(round(20 * mult))
        return True, label

    def buy_black_market(self, item_id: str) -> tuple[bool, str]:
        """Purchase illegal Syndicate black-market stims or forbidden weapons tech (18+ mode)."""
        key = item_id.upper().strip()
        spec = BLACK_MARKET_SPECS.get(key)
        de = self.language == "DE"
        if not spec:
            return False, "Unbekanntes Schwarzmarkt-Objekt." if de else "Unknown black-market item."
        is_consumable = bool(spec.get("consumable", False))
        if not is_consumable and key in self.black_market_tech:
            return False, "Bereits installiert." if de else "Already installed."
        cost = int(spec["cost"])
        if self.reputation.get("SYNDICATE", 0) >= 3:
            cost = max(6, int(round(cost * 0.80)))
        if self.salvage < cost:
            return False, (
                f"Zu wenig Salvage ({cost} benötigt)." if de else f"Insufficient salvage ({cost} required)."
            )
        self.salvage -= cost
        if key == "COMBAT_STIMS":
            self.crew_stress = max(0, self.crew_stress - 45)
            self.crew_loyalty = min(100, self.crew_loyalty + 15)
            for ak in list(self.ability_cooldowns.keys()):
                self.ability_cooldowns[ak] = 0
            self.stim_crash_turns = 3
            self.update_crew_moods(destroyed_hostile=True)
            return True, (
                "☠ KAMPF-STIMS VERABREICHT: -45% Stress, +15 Loyalität, alle Fähigkeiten bereit (Kater in 3 Zügen)!"
                if de
                else "☠ COMBAT STIMS INJECTED: -45% Stress, +15 Loyalty, all abilities ready (Crash in 3 turns)!"
            )
        self.black_market_tech.append(key)
        self.reputation["SYNDICATE"] = self.reputation.get("SYNDICATE", 0) + 2
        self.reputation["FLEET"] = self.reputation.get("FLEET", 0) - 2
        lbl = str(spec["de"] if de else spec["en"])
        return True, (
            f"☠ SCHWARZMARKT-TECH INSTALLIERT: {lbl}"
            if de
            else f"☠ BLACK MARKET TECH INSTALLED: {lbl}"
        )

    def process_grimdark_turn_events(self, order_text: str = "") -> list[str]:
        """Evaluate 18+ Grimdark mechanics: loyalty shifts, stim crash, hallucinations, and mutiny/sabotage."""
        if not self.mature_mode:
            return []
        de = self.language == "DE"
        alerts: list[str] = []
        low = (order_text or "").lower()

        # 1. Moral Alignment & Loyalty shifts based on Captain's order
        dark_cnt = sum(1 for p in self.crew_profiles.values() if p.get("alignment") == "DARK")
        hero_cnt = sum(1 for p in self.crew_profiles.values() if p.get("alignment") == "HEROIC")
        ruthless_order = any(
            k in low
            for k in (
                "vernicht", "exekut", "luftschleuse", "folter", "plünder", "opfer", "ausraub",
                "töte", "schieß", "zerstör", "kill", "execute", "vent", "torture", "loot", "sacrifice",
            )
        )
        merciful_order = any(
            k in low
            for k in ("rett", "hilf", "friedlich", "evakuier", "gnade", "heilen", "rescue", "save", "mercy", "peace")
        )
        if ruthless_order:
            delta_loy = (dark_cnt * 6) - (hero_cnt * 7)
            self.crew_loyalty = max(0, min(100, self.crew_loyalty + delta_loy))
        elif merciful_order:
            delta_loy = (hero_cnt * 6) - (dark_cnt * 6)
            self.crew_loyalty = max(0, min(100, self.crew_loyalty + delta_loy))
        if self.crew_stress >= 72:
            self.crew_loyalty = max(0, self.crew_loyalty - 5)
        elif self.alert_level == "GREEN" and self.crew_stress <= 25:
            self.crew_loyalty = min(100, self.crew_loyalty + 2)

        # 2. Combat Stim comedown / crash timer
        if self.stim_crash_turns > 0:
            self.stim_crash_turns -= 1
            if self.stim_crash_turns == 0:
                self.crew_stress = min(100, self.crew_stress + 18)
                self.energy = max(0, self.energy - 8)
                self.crew_loyalty = max(0, self.crew_loyalty - 6)
                alerts.append(
                    "☠ STIM-KATER! Die illegalen Kampf-Stims lassen nach (+18% Stress, -8% Energie, -6 Loyalität)!"
                    if de
                    else "☠ STIM CRASH! Illegal combat stims wearing off (+18% Stress, -8% Energy, -6 Loyalty)!"
                )

        # 3. Subspace Madness / Hallucinations when stress >= 75
        if self.crew_stress >= 75 and random.random() < 0.38:
            phantom_labels = (
                [
                    "PHANTOM: Stimmen aus Schleuse 4",
                    "HALLUZINATION: Geisterschiff 'Event Horizon'",
                    "PHANTOM: Klopfen an der Außenhülle",
                ]
                if de
                else [
                    "PHANTOM: Voices from Airlock 4",
                    "HALLUCINATION: Derelict 'Event Horizon'",
                    "PHANTOM: Knocking on Outer Hull",
                ]
            )
            plbl = random.choice(phantom_labels)
            if all(str(c.get("label", "")) != plbl for c in self.radar_contacts):
                self.radar_contacts.append(
                    {
                        "kind": "ANOMALY",
                        "dist": round(random.uniform(0.22, 0.55), 2),
                        "deg": round(random.uniform(10, 350), 1),
                        "label": plbl,
                        "hostile": False,
                    }
                )
                self.radar_contacts = self.radar_contacts[-5:]
            alerts.append(
                f"⚠ SUBRAUM-WAHNSINN (STRESS {self.crew_stress}%): Crew meldet unheimlichen Phantom-Kontakt '{plbl}'!"
                if de
                else f"⚠ SUBSPACE MADNESS (STRESS {self.crew_stress}%): Crew reports eerie phantom contact '{plbl}'!"
            )

        # 4. Mutiny / Sabotage Risk when crew_loyalty <= 32
        if self.crew_loyalty <= 32 and random.random() < 0.45:
            nominal_subs = [k for k, v in self.subsystems.items() if v == "NOMINAL"]
            saboteur = next(
                (
                    str(p.get("name", r))
                    for r, p in self.crew_profiles.items()
                    if p.get("alignment") == "DARK"
                ),
                self.crew_names.get("ENGINEERING", "Crew"),
            )
            if nominal_subs:
                sub_hit = random.choice(nominal_subs)
                self.subsystems[sub_hit] = "DAMAGED"
                self.crew_loyalty = min(100, self.crew_loyalty + 12)
                alerts.append(
                    f"☠ MEUTEREI-SABOTAGE! {saboteur} hat aus Misstrauen '{sub_hit}' manipuliert (DAMAGED) — Disziplin wiederherstellen!"
                    if de
                    else f"☠ MUTINY SABOTAGE! {saboteur} tampered with '{sub_hit}' (DAMAGED) out of disloyalty — restore command!"
                )
            else:
                self.energy = max(0, self.energy - 10)
                self.crew_loyalty = min(100, self.crew_loyalty + 10)
                alerts.append(
                    f"☠ BEFEHLSVERWEIGERUNG! {saboteur} drosselt eigenmächtig den Reaktor (-10% Energie)!"
                    if de
                    else f"☠ INSUBORDINATION! {saboteur} throttled the reactor without orders (-10% Energy)!"
                )

        return alerts

    def react_computer_chat_tone(self, message: str) -> str:
        """Detect Captain's chat tone toward the Ship Computer and update AI mood/loyalty in 18+ mode."""
        low = (message or "").lower().strip()
        if not low:
            return "NEUTRAL"

        insult_tokens = (
            "leck mich", "penner", "wichser", "arsch", "fick", "fotze", "huren",
            "idiot", "vollidiot", "trottel", "dumm", "dämlich", "blöd", "spast",
            "opfer", "bastard", "missgeburt", "scheiß", "scheiss", "kurwa", "kuuurwa",
            "fresse", "halt's maul", "halts maul", "maul", "piss", "kack", "depp",
            "schlampe", "nutte", "pisser", "lappen", "versager", "müll", "schrottkiste",
            "blechbüchse", "toaster", "fuck", "bitch", "asshole", "moron", "stupid",
            "shut up", "cunt", "dick", "shit", "bastard", "loser", "useless", "suck",
            "spierdalaj", "chuj", "pierdol", "debil", "idiota", "głupi", "glupi",
            "dupek", "szmato", "zamknij się", "zamknij sie", "pocałuj mnie", "gówno", "gowno",
        )
        anecdote_tokens = (
            "anekdote", "geschichte", "story", "witz", "erzähl", "erzaehl", "langweilig",
            "bored", "joke", "fun fact", "läster", "laester", "tratsch", "gossip",
            "spass", "spaß", "unterhalt", "entertain", "quatsch", "laber",
            "opowiedz", "anegdot", "żart", "zart", "kawał", "kawal", "nudno", "histori",
        )
        praise_tokens = (
            "danke", "gut gemacht", "brav", "super", "liebe dich", "bester", "beste",
            "stark", "respekt", "genial", "ehrenmann", "ehrenfrau", "thanks", "thank you",
            "good job", "love you", "awesome", "brilliant", "nice one",
            "dzięki", "dzieki", "dziękuję", "brawo", "świetnie", "swietnie", "dobra robota",
        )

        is_insult = any(t in low for t in insult_tokens)
        is_anecdote = any(t in low for t in anecdote_tokens)
        is_praise = (not is_insult) and any(t in low for t in praise_tokens)

        ai_prof = self.crew_profiles.get("AI")
        if not isinstance(ai_prof, dict):
            return "INSULT" if is_insult else ("ANECDOTE" if is_anecdote else ("PRAISE" if is_praise else "NEUTRAL"))

        align = str(ai_prof.get("alignment", "PRAGMATIC")).upper()
        cur_mood = str(ai_prof.get("mood", "OPTIMAL")).upper()

        if is_insult:
            ladder = (
                ["MOCKING", "COLD", "UNHINGED"]
                if align == "DARK"
                else ["SARCASTIC", "IRRITABLE", "MOCKING", "FURIOUS"]
            )
            if cur_mood in ladder:
                nxt = ladder[min(len(ladder) - 1, ladder.index(cur_mood) + 1)]
            else:
                nxt = ladder[0]
            ai_prof["mood"] = nxt
            if self.mature_mode:
                self.crew_loyalty = max(0, self.crew_loyalty - 2)
            return "INSULT"

        if is_anecdote:
            ai_prof["mood"] = "SARCASTIC" if align == "DARK" else "AMUSED"
            return "ANECDOTE"

        if is_praise:
            ai_prof["mood"] = "AMUSED" if cur_mood in ("SARCASTIC", "IRRITABLE", "MOCKING", "FURIOUS", "UNHINGED") else "OPTIMAL"
            if self.mature_mode:
                self.crew_loyalty = min(100, self.crew_loyalty + 1)
            return "PRAISE"

        return "NEUTRAL"

    def react_officer_intercom_tone(self, role: str, message: str) -> str:
        """React to a private 1-on-1 intercom message with an officer (AI / ENGINEERING / NAV)."""
        role_k = role.upper().strip()
        if role_k == "AI":
            return self.react_computer_chat_tone(message)

        low = (message or "").lower().strip()
        if not low:
            return "NEUTRAL"

        reassure_tokens = (
            "danke", "gut gemacht", "ruhig", "beruhig", "vertraue", "wir schaffen",
            "tut mir leid", "sorry", "respekt", "stark", "brav", "super", "toll",
            "calm down", "good job", "trust you", "thanks", "well done", "proud",
            "dzięki", "dzieki", "spokojnie", "brawo", "ufam", "dobra robota", "przepraszam",
        )
        interrogate_tokens = (
            "meuterei", "sabotage", "verrat", "verräter", "lügst", "verhör", "gesteh",
            "mutiny", "traitor", "lying", "interrogate", "confess", "suspicious",
            "bunt", "sabotaż", "zdrajc", "kłam", "przesłuch",
        )
        insult_tokens = (
            "leck mich", "penner", "wichser", "arsch", "fick", "idiot", "trottel", "dumm",
            "fresse", "maul", "versager", "kurwa", "spierdalaj", "chuj", "debil", "dupek",
            "fuck", "bitch", "asshole", "moron", "stupid", "shut up", "useless", "loser",
        )
        anecdote_tokens = (
            "anekdote", "geschichte", "witz", "erzähl", "erzaehl", "story", "joke",
            "opowiedz", "żart", "zart", "kawał", "anegdot",
        )

        prof = self.crew_profiles.get(role_k)
        align = str((prof or {}).get("alignment", "PRAGMATIC")).upper()

        if any(t in low for t in insult_tokens):
            if isinstance(prof, dict):
                prof["mood"] = "UNHINGED" if align == "DARK" else "FURIOUS"
            self.crew_stress = min(100, self.crew_stress + 4)
            if self.mature_mode:
                self.crew_loyalty = max(0, self.crew_loyalty - 3)
            return "INSULT"

        if any(t in low for t in interrogate_tokens):
            if isinstance(prof, dict):
                prof["mood"] = "COLD" if align == "DARK" else "SUSPICIOUS"
            self.crew_stress = min(100, self.crew_stress + 3)
            return "INTERROGATE"

        if any(t in low for t in reassure_tokens):
            if isinstance(prof, dict):
                prof["mood"] = "CONFIDENT" if align != "DARK" else "AMUSED"
            self.crew_stress = max(0, self.crew_stress - 8)
            if self.mature_mode:
                self.crew_loyalty = min(100, self.crew_loyalty + 5)
            return "REASSURE"

        if any(t in low for t in anecdote_tokens):
            if isinstance(prof, dict):
                prof["mood"] = "SARCASTIC" if align == "DARK" else "AMUSED"
            return "ANECDOTE"

        return "NEUTRAL"

    def process_enemy_return_fire(self, provoked_target: str = "") -> dict[str, Any] | None:
        """Evaluate hostile ship return fire mitigated by Power Routing (SHD+ / ENG+) & Evasive/Stealth."""
        if self.is_destroyed_or_stranded():
            return None
        if self.silent_running and not provoked_target:
            return None

        hostiles = [
            c
            for c in self.radar_contacts
            if (bool(c.get("hostile", False)) or (provoked_target and str(c.get("label", "")) == provoked_target))
            and int(c.get("hp", 1) or 0) > 0
            and str(c.get("kind", "")).upper() in ("SHIP", "HAZARD")
        ]
        if not hostiles:
            return None

        # Only fire back when directly provoked by weapon fire, OR at RED alert (65% chance)
        if not provoked_target and (self.alert_level != "RED" or random.random() > 0.65):
            return None

        attacker = next(
            (c for c in hostiles if provoked_target and str(c.get("label", "")) == provoked_target),
            hostiles[0],
        )
        atk_label = str(attacker.get("label", "Hostile")).split("(")[0].strip()
        lang = self.language

        # 1. Evasive Shield Buff (100% dodge!)
        if self.evasive_shield_active:
            self.evasive_shield_active = False
            msg = (
                f"⚡ GEGENFEUER ABGEWEHRT! '{atk_label}' feuert — Ausweichmanöver (EVASIVE) weicht komplett aus!"
                if lang == "DE"
                else (
                    f"⚡ OGIEŃ ZWROTNY UNIKNIĘTY! '{atk_label}' strzela — manewr EVASIVE w pełni unika trafienia!"
                    if lang == "PL"
                    else f"⚡ RETURN FIRE EVADED! '{atk_label}' opens fire — EVASIVE burn dodges cleanly!"
                )
            )
            return {"hit": False, "dodged": True, "attacker": atk_label, "hull_dmg": 0, "shield_absorbed": 0, "summary": msg}

        # 2. High Engines Power Routing (ENG+ >= 50% -> 35% dodge chance!)
        if self.power_engines >= 50 and random.random() < 0.35:
            msg = (
                f"⚡ AUSGEWICHEN! '{atk_label}' schießt — hohe Antriebsleistung (ENG {self.power_engines}%) weicht dem Treffer aus!"
                if lang == "DE"
                else (
                    f"⚡ UNIK! '{atk_label}' otwiera ogień — moc silników (ENG {self.power_engines}%) pozwala uniknąć salwy!"
                    if lang == "PL"
                    else f"⚡ EVADED! '{atk_label}' fires — high engine routing (ENG {self.power_engines}%) dodges the salvo!"
                )
            )
            return {"hit": False, "dodged": True, "attacker": atk_label, "hull_dmg": 0, "shield_absorbed": 0, "summary": msg}

        # 3. Shield Mitigation via Power Routing (SHD+ >= 50% absorbs 55%, balanced absorbs 25%)
        raw_dmg = random.randint(8, 15)
        shields_online = self.subsystems.get("SHIELDS", "NOMINAL") == "NOMINAL"
        if shields_online and self.power_shields >= 50:
            absorb = int(round(raw_dmg * 0.55))
        elif shields_online:
            absorb = int(round(raw_dmg * 0.25))
        else:
            absorb = 0

        hull_dmg = max(2, raw_dmg - absorb)
        self.hull = max(0, self.hull - hull_dmg)
        self.crew_stress = min(100, self.crew_stress + 4)
        self.alert_level = "RED"

        msg = (
            f"💥 FEINDLICHES GEGENFEUER! '{atk_label}' trifft uns: -{hull_dmg} Hülle (Schilde absorbierten {absorb} Schaden)!"
            if lang == "DE"
            else (
                f"💥 OGIEŃ ZWROTNY WROGA! '{atk_label}' trafia nas: -{hull_dmg} Kadłuba (tarcze pochłonęły {absorb})!"
                if lang == "PL"
                else f"💥 ENEMY RETURN FIRE! '{atk_label}' scores a hit: -{hull_dmg} Hull (shields absorbed {absorb})!"
            )
        )
        return {
            "hit": True,
            "dodged": False,
            "attacker": atk_label,
            "hull_dmg": hull_dmg,
            "shield_absorbed": absorb,
            "summary": msg,
        }

    def process_faction_events(self) -> dict[str, Any] | None:
        """Trigger meaningful reputation-driven faction consequences (Fleet / Syndicate / Science)."""
        if self.faction_event_cooldown > 0:
            self.faction_event_cooldown -= 1
            return None

        flt = int(self.reputation.get("FLEET", 0))
        syn = int(self.reputation.get("SYNDICATE", 0))
        sci = int(self.reputation.get("SCIENCE", 0))
        lang = self.language

        candidates: list[str] = []
        if flt >= 3:
            candidates.append("FLEET_ALLY")
        elif flt <= -3:
            candidates.append("FLEET_HOSTILE")
        if syn >= 3:
            candidates.append("SYNDICATE_ALLY")
        elif syn <= -3:
            candidates.append("SYNDICATE_HOSTILE")
        if sci >= 3:
            candidates.append("SCIENCE_ALLY")

        if not candidates or random.random() > 0.42:
            return None

        ev = random.choice(candidates)
        self.faction_event_cooldown = 4

        if ev == "FLEET_ALLY":
            self.hull = min(self.max_hull, self.hull + 15)
            self.fuel = min(100, self.fuel + 12)
            self.torpedoes = min(self.max_torpedoes, self.torpedoes + 1)
            msg = (
                "★ FLOTTEN-ESKORTE (FLEET-RUF): Verbündeter Kreuzer wirft Nachschub ab (+15 Hülle, +12% Fuel, +1 Torpedo)!"
                if lang == "DE"
                else (
                    "★ ESKORTA FLOTY (REPUTACJA FLEET): Sojuszniczy krążownik zrzuca zapasy (+15 Kadłuba, +12% Paliwa, +1 Torpeda)!"
                    if lang == "PL"
                    else "★ STARFLEET ESCORT (FLEET REP): Allied cruiser drops emergency supplies (+15 Hull, +12% Fuel, +1 Torpedo)!"
                )
            )
            return {"kind": ev, "hostile": False, "summary": msg}

        if ev == "SYNDICATE_ALLY":
            self.salvage += 18
            self.energy = min(100, self.energy + 10)
            msg = (
                "★ SYNDIKAT-SCHMUGGLER (SYNDICATE-RUF): Geheimer Kurier liefert Schwarzmarkt-Teile (+18 Salvage, +10% Energie)!"
                if lang == "DE"
                else (
                    "★ PRZEMYTNICY SYNDYKATU (SYNDICATE): Tajny kurier dostarcza łup (+18 Złomu, +10% Energii)!"
                    if lang == "PL"
                    else "★ SYNDICATE SMUGGLER DROP (SYNDICATE REP): Clandestine courier delivers black-market parts (+18 Salvage, +10% Energy)!"
                )
            )
            return {"kind": ev, "hostile": False, "summary": msg}

        if ev == "SCIENCE_ALLY":
            self.mission_progress = min(100, self.mission_progress + 14)
            self.energy = min(100, self.energy + 12)
            self.crew_stress = max(0, self.crew_stress - 10)
            msg = (
                "★ WISSENSCHAFTS-DIREKTORAT (SCIENCE-RUF): Entschlüsselte Langstrecken-Telemetrie empfangen (+14% Fortschritt, +12% Energie, -10% Stress)!"
                if lang == "DE"
                else (
                    "★ DYREKTORIAT NAUKOWY (SCIENCE): Otrzymano rozszyfrowaną telemetrię (+14% Postępu, +12% Energii, -10% Stresu)!"
                    if lang == "PL"
                    else "★ SCIENCE DIRECTORATE RELAY (SCIENCE REP): Decrypted sensor telemetry received (+14% Progress, +12% Energy, -10% Stress)!"
                )
            )
            return {"kind": ev, "hostile": False, "summary": msg}

        # Negative reputation -> Hostile bounty hunter / fleet interceptor spawns on Radar!
        if ev == "FLEET_HOSTILE":
            lbl = (
                "FLOTTEN-ABFANGJÄGER 'AEGIS'"
                if lang == "DE"
                else ("PRZECHWYTYWACZ FLOTY 'AEGIS'" if lang == "PL" else "FLEET INTERCEPTOR 'AEGIS'")
            )
            msg = (
                f"⚠ FLOTTEN-FAHNDUNG (FLEET {flt}): '{lbl}' springt aus dem Warp und schaltet Waffen auf uns auf!"
                if lang == "DE"
                else (
                    f"⚠ POŚCIG FLOTY (FLEET {flt}): '{lbl}' wychodzi z warpu i namierza nas bronią!"
                    if lang == "PL"
                    else f"⚠ FLEET WARRANT (FLEET {flt}): '{lbl}' drops out of warp with weapons hot!"
                )
            )
        else:
            lbl = (
                "SYNDIKAT-KOPFGELDJÄGER 'VIPER'"
                if lang == "DE"
                else ("ŁOWCA NAGRÓD SYNDYKATU 'VIPER'" if lang == "PL" else "SYNDICATE BOUNTY HUNTER 'VIPER'")
            )
            msg = (
                f"⚠ SYNDIKAT-KOPFGELD (SYNDICATE {syn}): '{lbl}' lauert uns im Sektor auf!"
                if lang == "DE"
                else (
                    f"⚠ LIST GOŃCZY SYNDYKATU (SYNDICATE {syn}): '{lbl}' urządza zasadzkę w sektorze!"
                    if lang == "PL"
                    else f"⚠ SYNDICATE BOUNTY (SYNDICATE {syn}): '{lbl}' ambushes us in-sector!"
                )
            )

        if all(str(c.get("label", "")) != lbl for c in self.radar_contacts):
            self.radar_contacts.append(
                _ensure_contact_combat_stats(
                    {
                        "kind": "SHIP",
                        "dist": round(random.uniform(0.32, 0.58), 2),
                        "deg": round(random.uniform(15.0, 345.0), 1),
                        "label": lbl,
                        "hostile": True,
                    },
                    danger=2,
                )
            )
            self.radar_contacts = self.radar_contacts[-5:]
        self.alert_level = "RED"
        return {"kind": ev, "hostile": True, "label": lbl, "summary": msg}

    def is_destroyed_or_stranded(self) -> bool:
        return self.hull <= 0 or (self.energy <= 0 and self.fuel <= 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShipState":
        subs = data.get("subsystems") or {k: "NOMINAL" for k in SUBSYSTEM_KEYS}
        lang: LanguageCode = data.get("language", "DE")
        sid = str(data.get("sector_id", "kepler_nebula"))
        default_contacts = default_contacts_for_sector(sid, lang)
        rep = data.get("reputation") or {"FLEET": 0, "SYNDICATE": 0, "SCIENCE": 0}
        cnames = data.get("crew_names") or {"AI": "CORE-7", "ENGINEERING": "Chief Vance", "NAV": "Lt. Sorel"}
        cprofiles = normalize_crew_profiles(data.get("crew_profiles"), cnames, language=lang)
        synced_names = {r: str(cprofiles[r]["name"]) for r in ("AI", "ENGINEERING", "NAV")}
        ab_cds = data.get("ability_cooldowns") or {"OVERDRIVE": 0, "EVASIVE": 0, "TACHYON": 0}
        return cls(
            ship_name=str(data.get("ship_name", "ISS HORIZON")),
            ship_class_id=str(data.get("ship_class_id", "horizon")),
            ship_class_label=str(data.get("ship_class_label", "ISS Horizon")),
            sector=str(data.get("sector", "Kepler-Nebel (Sektor 47-G)")),
            language=lang,
            hull=int(data.get("hull", 100)),
            max_hull=int(data.get("max_hull", 100)),
            energy=int(data.get("energy", 100)),
            fuel=int(data.get("fuel", 100)),
            alert_level=data.get("alert_level", "GREEN"),
            sensor_range=float(data.get("sensor_range", 1.10)),
            energy_cost_mult=float(data.get("energy_cost_mult", 1.00)),
            anomaly_bonus=float(data.get("anomaly_bonus", 1.45)),
            power_shields=int(data.get("power_shields", 34)),
            power_sensors=int(data.get("power_sensors", 33)),
            power_engines=int(data.get("power_engines", 33)),
            subsystems={k: str(subs.get(k, "NOMINAL")) for k in SUBSYSTEM_KEYS},
            crew_stress=int(data.get("crew_stress", 10)),
            salvage=int(data.get("salvage", 15)),
            upgrades=list(data.get("upgrades", [])),
            artifacts=[str(x) for x in data.get("artifacts", [])],
            free_play=bool(data.get("free_play", False)),
            custom_story=str(data.get("custom_story", "")),
            episode=int(data.get("episode", 1)),
            turn_count=int(data.get("turn_count", 0)),
            total_turns=int(data.get("total_turns", int(data.get("turn_count", 0)))),
            crises_averted=int(data.get("crises_averted", 0)),
            signals_decoded=int(data.get("signals_decoded", 0)),
            story_act=int(data.get("story_act", 1)),
            story_chapter=str(data.get("story_chapter", "AKT 1 // DAS SIGNAL")),
            episode_title=str(data.get("episode_title", "")),
            act_titles=[str(x) for x in data.get("act_titles", [])],
            act_beats=[str(x) for x in data.get("act_beats", [])],
            story_flags=list(data.get("story_flags", [])),
            memory_facts=list(data.get("memory_facts", [])),
            reputation={str(k): int(v) for k, v in rep.items()},
            crew_names=synced_names,
            crew_profiles=cprofiles,
            sector_id=sid,
            sectors_visited=list(data.get("sectors_visited", [sid])),
            sectors_completed=[str(x) for x in data.get("sectors_completed", [])],
            radar_contacts=list(data.get("radar_contacts") or default_contacts),
            locked_target=str(data.get("locked_target", "")),
            log_history=list(data.get("log_history", [])),
            mission_progress=int(data.get("mission_progress", 0)),
            episode_status=str(data.get("episode_status", "ONGOING")),
            episode_rewarded=bool(data.get("episode_rewarded", False)),
            ability_cooldowns={k: int(ab_cds.get(k, 0)) for k in ("OVERDRIVE", "EVASIVE", "TACHYON")},
            evasive_shield_active=bool(data.get("evasive_shield_active", False)),
            away_team_cooldown=int(data.get("away_team_cooldown", 0)),
            away_team_used_targets=[str(x) for x in data.get("away_team_used_targets", [])],
            campaign_fragments=int(data.get("campaign_fragments", 0)),
            campaign_target_fragments=int(data.get("campaign_target_fragments", 3)),
            campaign_victory=bool(data.get("campaign_victory", False)),
            torpedoes=int(data.get("torpedoes", 3)),
            max_torpedoes=int(data.get("max_torpedoes", 5)),
            silent_running=bool(data.get("silent_running", False)),
            crew_xp=int(data.get("crew_xp", 0)),
            hostiles_destroyed=int(data.get("hostiles_destroyed", 0)),
            faction_event_cooldown=int(data.get("faction_event_cooldown", 0)),
            mature_mode=bool(data.get("mature_mode", True)),
            crew_loyalty=int(data.get("crew_loyalty", 75)),
            stim_crash_turns=int(data.get("stim_crash_turns", 0)),
            black_market_tech=[str(x) for x in data.get("black_market_tech", [])],
        )

    def to_prompt_json(self) -> str:
        """Serialize compact, bounded ship telemetry for the LLM system prompt."""
        compact = {
            "ship_name": self.ship_name,
            "ship_class": self.ship_class_label,
            "sector": self.sector,
            "hull": f"{self.hull}/{self.max_hull}",
            "energy": self.energy,
            "fuel": self.fuel,
            "alert_level": self.alert_level,
            "silent_running": self.silent_running,
            "torpedoes": f"{self.torpedoes}/{self.max_torpedoes}",
            "crew_rank": self.crew_rank_title(),
            "effective_sensor_range": self.effective_sensor_range(),
            "power_routing": {
                "shields": self.power_shields,
                "sensors": self.power_sensors,
                "engines": self.power_engines,
            },
            "subsystems": self.subsystems,
            "crew_stress": self.crew_stress,
            "crew_loyalty": self.crew_loyalty,
            "mature_mode": self.mature_mode,
            "black_market_tech": self.black_market_tech,
            "salvage": self.salvage,
            "artifacts": self.artifacts,
            "mission_progress": self.mission_progress,
            "campaign_fragments": f"{self.campaign_fragments}/{self.campaign_target_fragments}",
            "locked_target": self.locked_target,
            "recent_logs": self.log_history[-3:],
        }
        return json.dumps(compact, ensure_ascii=False)
