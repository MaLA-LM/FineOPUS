"""The 20 African languages used in the experiments.

Training-corpus codes differ from FLORES-200 codes for Swahili (swa_Latn in the
corpora, swh_Latn in FLORES-200), so each entry maps corpus code -> FLORES code.
"""

LANGS = {
    "hau_Latn": "hau_Latn",  # Hausa
    "yor_Latn": "yor_Latn",  # Yoruba
    "ibo_Latn": "ibo_Latn",  # Igbo
    "swa_Latn": "swh_Latn",  # Swahili
    "amh_Ethi": "amh_Ethi",  # Amharic
    "zul_Latn": "zul_Latn",  # Zulu
    "xho_Latn": "xho_Latn",  # Xhosa
    "kin_Latn": "kin_Latn",  # Kinyarwanda
    "som_Latn": "som_Latn",  # Somali
    "tir_Ethi": "tir_Ethi",  # Tigrinya
    "wol_Latn": "wol_Latn",  # Wolof
    "bam_Latn": "bam_Latn",  # Bambara
    "fon_Latn": "fon_Latn",  # Fon
    "ewe_Latn": "ewe_Latn",  # Ewe
    "lin_Latn": "lin_Latn",  # Lingala
    "twi_Latn": "twi_Latn",  # Twi
    "sna_Latn": "sna_Latn",  # Shona
    "lug_Latn": "lug_Latn",  # Luganda
    "tsn_Latn": "tsn_Latn",  # Tswana
    "nya_Latn": "nya_Latn",  # Chichewa
}


def parse_langs(arg: str | None) -> dict[str, str]:
    """'all' (default) or a comma-separated list of corpus language codes."""
    if not arg or arg == "all":
        return dict(LANGS)
    out = {}
    for code in arg.split(","):
        code = code.strip()
        if code not in LANGS:
            raise SystemExit(f"Unknown language {code!r}; known: {', '.join(LANGS)}")
        out[code] = LANGS[code]
    return out
