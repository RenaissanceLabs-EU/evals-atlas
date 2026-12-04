#!/usr/bin/env python3
"""Normalize language tags in dist/data/catalog.json.gz to canonical ISO 639-1 codes
and compute the Language x Capability matrix in dist/data/manifest.json.
"""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "dist" / "data"

LANG_NAMES = {
    "en": "English", "zh": "Chinese", "es": "Spanish", "fr": "French", "de": "German",
    "ru": "Russian", "ja": "Japanese", "ko": "Korean", "ar": "Arabic", "hi": "Hindi",
    "pt": "Portuguese", "it": "Italian", "nl": "Dutch", "pl": "Polish", "tr": "Turkish",
    "vi": "Vietnamese", "sv": "Swedish", "da": "Danish", "no": "Norwegian", "fi": "Finnish",
    "cs": "Czech", "sk": "Slovak", "uk": "Ukrainian", "ro": "Romanian", "hu": "Hungarian",
    "el": "Greek", "bg": "Bulgarian", "hr": "Croatian", "sr": "Serbian", "sl": "Slovenian",
    "lt": "Lithuanian", "lv": "Latvian", "et": "Estonian", "ca": "Catalan", "eu": "Basque",
    "gl": "Galician", "is": "Icelandic", "ga": "Irish", "cy": "Welsh", "mt": "Maltese",
    "he": "Hebrew", "fa": "Persian", "ur": "Urdu", "bn": "Bengali", "ta": "Tamil",
    "te": "Telugu", "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam",
    "pa": "Punjabi", "as": "Assamese", "or": "Odia", "ne": "Nepali", "si": "Sinhala",
    "th": "Thai", "id": "Indonesian", "ms": "Malay", "tl": "Tagalog", "my": "Burmese",
    "km": "Khmer", "lo": "Lao", "jv": "Javanese", "su": "Sundanese",
    "sw": "Swahili", "am": "Amharic", "ha": "Hausa", "yo": "Yoruba", "ig": "Igbo",
    "zu": "Zulu", "xh": "Xhosa", "af": "Afrikaans", "so": "Somali", "om": "Oromo",
    "rw": "Kinyarwanda", "wo": "Wolof", "bm": "Bambara", "ti": "Tigrinya", "sn": "Shona",
    "ka": "Georgian", "hy": "Armenian", "az": "Azerbaijani", "kk": "Kazakh", "uz": "Uzbek",
    "ky": "Kyrgyz", "mn": "Mongolian", "sq": "Albanian", "mk": "Macedonian", "bs": "Bosnian",
    "be": "Belarusian", "ku": "Kurdish", "ps": "Pashto", "qu": "Quechua", "gn": "Guarani",
}

ALIASES = {
    # ISO 639-3 & English names -> ISO 639-1
    "eng": "en", "english": "en",
    "zho": "zh", "cmn": "zh", "chinese": "zh", "mandarin chinese": "zh", "yue": "zh", "yue chinese": "zh", "literary chinese": "zh",
    "spa": "es", "spanish": "es", "esp": "es",
    "fra": "fr", "fre": "fr", "french": "fr",
    "deu": "de", "ger": "de", "german": "de", "swiss german": "de",
    "rus": "ru", "russian": "ru",
    "jpn": "ja", "japanese": "ja",
    "kor": "ko", "korean": "ko",
    "ara": "ar", "arabic": "ar", "standard arabic": "ar", "egyptian arabic": "ar", "arq": "ar", "ary": "ar", "south levantine arabic": "ar",
    "hin": "hi", "hindi": "hi",
    "por": "pt", "portuguese": "pt",
    "ita": "it", "italian": "it",
    "nld": "nl", "dut": "nl", "dutch": "nl",
    "pol": "pl", "polish": "pl",
    "tur": "tr", "turkish": "tr",
    "vie": "vi", "vietnamese": "vi",
    "swe": "sv", "swedish": "sv",
    "dan": "da", "danish": "da",
    "nor": "no", "nob": "no", "nno": "no", "norwegian": "no", "norwegian bokmål": "no", "norwegian nynorsk": "no",
    "fin": "fi", "finnish": "fi",
    "ces": "cs", "cze": "cs", "czech": "cs",
    "slk": "sk", "slo": "sk", "slovak": "sk",
    "ukr": "uk", "ukrainian": "uk",
    "ron": "ro", "rum": "ro", "romanian": "ro",
    "hun": "hu", "hungarian": "hu",
    "ell": "el", "gre": "el", "greek": "el", "modern greek": "el", "modern greek (1453": "el",
    "bul": "bg", "bulgarian": "bg",
    "hrv": "hr", "croatian": "hr",
    "srp": "sr", "serbian": "sr",
    "slv": "sl", "slovenian": "sl",
    "lit": "lt", "lithuanian": "lt",
    "lav": "lv", "latvian": "lv",
    "est": "et", "estonian": "et",
    "cat": "ca", "catalan": "ca",
    "eus": "eu", "baq": "eu", "basque": "eu",
    "glg": "gl", "galician": "gl",
    "isl": "is", "ice": "is", "icelandic": "is",
    "gle": "ga", "irish": "ga",
    "cym": "cy", "wel": "cy", "welsh": "cy",
    "mlt": "mt", "maltese": "mt",
    "heb": "he", "hebrew": "he",
    "fas": "fa", "per": "fa", "persian": "fa", "iranian persian": "fa",
    "urd": "ur", "urdu": "ur",
    "ben": "bn", "bengali": "bn", "bangala": "bn",
    "tam": "ta", "tamil": "ta",
    "tel": "te", "telugu": "te",
    "mar": "mr", "marathi": "mr",
    "guj": "gu", "gujarati": "gu",
    "kan": "kn", "kannada": "kn",
    "mal": "ml", "malayalam": "ml",
    "pan": "pa", "punjabi": "pa", "western panjabi": "pa",
    "asm": "as", "assamese": "as",
    "ory": "or", "odia": "or", "oriya (macrolanguage)": "or",
    "nep": "ne", "nepali (individual language)": "ne", "nepali (macrolanguage)": "ne",
    "sin": "si", "sinhala": "si",
    "tha": "th", "thai": "th",
    "ind": "id", "indonesian": "id",
    "msa": "ms", "may": "ms", "malay (macrolanguage)": "ms",
    "fil": "tl", "tgl": "tl", "tagalog": "tl",
    "mya": "my", "burmese": "my",
    "khm": "km", "central khmer": "km",
    "lao": "lo",
    "jav": "jv", "javanese": "jv",
    "sun": "su", "sundanese": "su",
    "swa": "sw", "swh": "sw", "swahili": "sw", "swahili (macrolanguage)": "sw",
    "amh": "am", "amharic": "am",
    "hau": "ha", "hausa": "ha",
    "yor": "yo", "yoruba": "yo",
    "ibo": "ig", "igbo": "ig",
    "zul": "zu", "zulu": "zu",
    "xho": "xh", "xhosa": "xh",
    "afr": "af", "afrikaans": "af",
    "som": "so", "somali": "so",
    "orm": "om", "oromo": "om", "gaz": "om",
    "kin": "rw", "kinyarwanda": "rw",
    "wol": "wo", "wolof": "wo",
    "bam": "bm", "bambara": "bm",
    "tir": "ti", "tigrinya": "ti",
    "sna": "sn", "shona": "sn",
    "kat": "ka", "georgian": "ka",
    "hye": "hy", "armenian": "hy",
    "aze": "az", "azerbaijani": "az", "south azerbaijani": "az",
    "kaz": "kk", "kazakh": "kk",
    "uzb": "uz", "uzbek": "uz",
    "kir": "ky", "kirghiz": "ky",
    "mon": "mn", "mongolian": "mn",
    "sqi": "sq", "albanian": "sq", "tosk albanian": "sq",
    "mkd": "mk", "macedonian": "mk",
    "bos": "bs", "bosnian": "bs",
    "bel": "be", "belarusian": "be",
    "kur": "ku", "kurdish": "ku", "northern kurdish": "ku", "central kurdish": "ku",
    "pus": "ps", "pushto": "ps",
    "que": "qu", "quechua": "qu",
    "grn": "gn", "guarani": "gn",
}

PILLARS = {
    "trust": {"factuality", "grounding", "abstention", "safety", "medical"},
    "reason": {"reasoning", "math", "knowledge", "science", "coding"},
    "act": {"agents", "instruction-following", "retrieval", "long-context", "multilingual"},
    "perceive": {"vision", "audio", "video", "robotics", "tabular"},
}


def norm_lang(raw):
    k = str(raw or "").strip().lower()
    if k in LANG_NAMES:
        return k
    return ALIASES.get(k)


def main():
    cat_path = DATA / "catalog.json.gz"
    man_path = DATA / "manifest.json"
    catalog = json.loads(gzip.decompress(cat_path.read_bytes()))
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    lang_counts = Counter()
    lang_pillars = defaultdict(lambda: Counter())
    lang_domains = defaultdict(lambda: Counter())

    for r in catalog:
        normed = []
        seen = set()
        for raw in (r.get("languages") or []):
            code = norm_lang(raw)
            if code and code not in seen:
                seen.add(code)
                normed.append(code)
        r["languages"] = normed
        doms = set(r.get("domains") or [])
        for code in normed:
            lang_counts[code] += 1
            for d in doms:
                lang_domains[code][d] += 1
            for p_name, p_doms in PILLARS.items():
                if doms & p_doms:
                    lang_pillars[code][p_name] += 1

    # Write updated catalog.json.gz
    raw_cat = json.dumps(catalog, ensure_ascii=False, separators=(",", ":")).encode()
    cat_path.write_bytes(gzip.compress(raw_cat, mtime=0))

    # Build clean languageMatrix sorted by total count desc
    lang_matrix = []
    for code, count in lang_counts.most_common():
        lang_matrix.append({
            "code": code,
            "name": LANG_NAMES.get(code, code),
            "total": count,
            "pillars": {
                "trust": lang_pillars[code]["trust"],
                "reason": lang_pillars[code]["reason"],
                "act": lang_pillars[code]["act"],
                "perceive": lang_pillars[code]["perceive"],
            },
            "topDomains": dict(lang_domains[code].most_common(4)),
        })

    manifest["languageCounts"] = {code: count for code, count in lang_counts.most_common()}
    manifest["languageNames"] = {code: LANG_NAMES[code] for code in lang_counts if code in LANG_NAMES}
    manifest["languageMatrix"] = lang_matrix
    manifest["assets"]["catalog.json.gz"] = {
        "bytes": cat_path.stat().st_size,
        "sha256": hashlib.sha256(cat_path.read_bytes()).hexdigest(),
    }
    manifest["version"] = hashlib.sha256(json.dumps(manifest["assets"], sort_keys=True).encode()).hexdigest()[:16]
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print(f"Normalized languages across {len(catalog):,} records -> {len(lang_matrix)} canonical ISO 639-1 languages")
    for row in lang_matrix[:15]:
        print(f"  {row['code']:3s} {row['name']:12s} total={row['total']:4d}  pillars={row['pillars']}")


if __name__ == "__main__":
    main()
