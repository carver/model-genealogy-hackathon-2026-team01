"""Factual recall prompt suite for Plato's Key representation tracking.

Constructs deterministic (relation, subject, answer, prompt) items with exact
character spans for the subject so the last subject token can be located under
any tokenizer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FactItem:
    fact_id: str
    relation: str
    subject: str
    answer: str
    prefix: str
    suffix: str
    split: str  # "train" or "test"

    @property
    def prompt(self) -> str:
        return f"{self.prefix}{self.subject}{self.suffix}"


# Standard geographic and scientific facts with short unambiguous answers.
COUNTRY_CAPITALS: list[tuple[str, str]] = [
    ("France", "Paris"),
    ("Germany", "Berlin"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Portugal", "Lisbon"),
    ("Japan", "Tokyo"),
    ("South Korea", "Seoul"),
    ("China", "Beijing"),
    ("India", "New Delhi"),
    ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"),
    ("Indonesia", "Jakarta"),
    ("Philippines", "Manila"),
    ("Egypt", "Cairo"),
    ("Kenya", "Nairobi"),
    ("Nigeria", "Abuja"),
    ("Morocco", "Rabat"),
    ("Argentina", "Buenos Aires"),
    ("Brazil", "Brasilia"),
    ("Chile", "Santiago"),
    ("Peru", "Lima"),
    ("Colombia", "Bogota"),
    ("Mexico", "Mexico City"),
    ("Canada", "Ottawa"),
    ("Australia", "Canberra"),
    ("New Zealand", "Wellington"),
    ("Greece", "Athens"),
    ("Turkey", "Ankara"),
    ("Poland", "Warsaw"),
    ("Austria", "Vienna"),
    ("Hungary", "Budapest"),
    ("Czechia", "Prague"),
    ("Sweden", "Stockholm"),
    ("Norway", "Oslo"),
    ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"),
    ("Ireland", "Dublin"),
    ("Belgium", "Brussels"),
    ("Netherlands", "Amsterdam"),
    ("Switzerland", "Bern"),
    ("Romania", "Bucharest"),
    ("Bulgaria", "Sofia"),
    ("Croatia", "Zagreb"),
    ("Serbia", "Belgrade"),
    ("Ukraine", "Kyiv"),
    ("Russia", "Moscow"),
    ("Iran", "Tehran"),
    ("Iraq", "Baghdad"),
    ("Israel", "Jerusalem"),
    ("Jordan", "Amman"),
    ("Lebanon", "Beirut"),
    ("Saudi Arabia", "Riyadh"),
    ("Pakistan", "Islamabad"),
    ("Bangladesh", "Dhaka"),
    ("Nepal", "Kathmandu"),
    ("Malaysia", "Kuala Lumpur"),
    ("Cuba", "Havana"),
    ("Jamaica", "Kingston"),
    ("Iceland", "Reykjavik"),
    ("Ethiopia", "Addis Ababa"),
]

CITY_COUNTRIES: list[tuple[str, str]] = [
    ("Kyoto", "Japan"),
    ("Osaka", "Japan"),
    ("Munich", "Germany"),
    ("Hamburg", "Germany"),
    ("Milan", "Italy"),
    ("Venice", "Italy"),
    ("Barcelona", "Spain"),
    ("Seville", "Spain"),
    ("Lyon", "France"),
    ("Marseille", "France"),
    ("Toronto", "Canada"),
    ("Vancouver", "Canada"),
    ("Sydney", "Australia"),
    ("Melbourne", "Australia"),
    ("Mumbai", "India"),
    ("Kolkata", "India"),
    ("Shanghai", "China"),
    ("Guangzhou", "China"),
    ("Busan", "South Korea"),
    ("Istanbul", "Turkey"),
    ("Alexandria", "Egypt"),
    ("Casablanca", "Morocco"),
    ("Lagos", "Nigeria"),
    ("Johannesburg", "South Africa"),
    ("Sao Paulo", "Brazil"),
    ("Guadalajara", "Mexico"),
    ("Medellin", "Colombia"),
    ("Auckland", "New Zealand"),
    ("Zurich", "Switzerland"),
    ("Geneva", "Switzerland"),
    ("Rotterdam", "Netherlands"),
    ("Antwerp", "Belgium"),
    ("Krakow", "Poland"),
    ("Gothenburg", "Sweden"),
    ("Bergen", "Norway"),
    ("Cork", "Ireland"),
    ("Edinburgh", "Scotland"),
    ("Manchester", "England"),
    ("Porto", "Portugal"),
    ("Thessaloniki", "Greece"),
    ("Karachi", "Pakistan"),
    ("Lahore", "Pakistan"),
    ("Chiang Mai", "Thailand"),
    ("Surabaya", "Indonesia"),
    ("Cebu", "Philippines"),
]

STATE_CAPITALS: list[tuple[str, str]] = [
    ("California", "Sacramento"),
    ("Texas", "Austin"),
    ("Florida", "Tallahassee"),
    ("New York", "Albany"),
    ("Illinois", "Springfield"),
    ("Pennsylvania", "Harrisburg"),
    ("Ohio", "Columbus"),
    ("Georgia", "Atlanta"),
    ("Michigan", "Lansing"),
    ("Arizona", "Phoenix"),
    ("Colorado", "Denver"),
    ("Washington", "Olympia"),
    ("Oregon", "Salem"),
    ("Massachusetts", "Boston"),
    ("Virginia", "Richmond"),
    ("Minnesota", "Saint Paul"),
    ("Wisconsin", "Madison"),
    ("Indiana", "Indianapolis"),
    ("Tennessee", "Nashville"),
    ("Missouri", "Jefferson City"),
    ("Maryland", "Annapolis"),
    ("Alabama", "Montgomery"),
    ("Louisiana", "Baton Rouge"),
    ("Kentucky", "Frankfort"),
    ("Oklahoma", "Oklahoma City"),
    ("Utah", "Salt Lake City"),
    ("Nevada", "Carson City"),
    ("Kansas", "Topeka"),
    ("Nebraska", "Lincoln"),
    ("Iowa", "Des Moines"),
    ("Arkansas", "Little Rock"),
    ("Mississippi", "Jackson"),
    ("Idaho", "Boise"),
    ("Hawaii", "Honolulu"),
    ("Alaska", "Juneau"),
    ("Maine", "Augusta"),
    ("Vermont", "Montpelier"),
    ("Montana", "Helena"),
    ("Wyoming", "Cheyenne"),
    ("Delaware", "Dover"),
]

ELEMENT_SYMBOLS: list[tuple[str, str]] = [
    ("Hydrogen", "H"),
    ("Helium", "He"),
    ("Lithium", "Li"),
    ("Carbon", "C"),
    ("Nitrogen", "N"),
    ("Oxygen", "O"),
    ("Fluorine", "F"),
    ("Neon", "Ne"),
    ("Sodium", "Na"),
    ("Magnesium", "Mg"),
    ("Aluminum", "Al"),
    ("Silicon", "Si"),
    ("Phosphorus", "P"),
    ("Sulfur", "S"),
    ("Chlorine", "Cl"),
    ("Argon", "Ar"),
    ("Potassium", "K"),
    ("Calcium", "Ca"),
    ("Titanium", "Ti"),
    ("Chromium", "Cr"),
    ("Iron", "Fe"),
    ("Cobalt", "Co"),
    ("Nickel", "Ni"),
    ("Copper", "Cu"),
    ("Zinc", "Zn"),
    ("Bromine", "Br"),
    ("Silver", "Ag"),
    ("Tin", "Sn"),
    ("Iodine", "I"),
    ("Tungsten", "W"),
    ("Platinum", "Pt"),
    ("Gold", "Au"),
    ("Mercury", "Hg"),
    ("Lead", "Pb"),
    ("Uranium", "U"),
    ("Boron", "B"),
    ("Beryllium", "Be"),
    ("Manganese", "Mn"),
    ("Barium", "Ba"),
    ("Radium", "Ra"),
]

STATE_ABBREVS: list[tuple[str, str]] = [
    ("California", "CA"),
    ("Texas", "TX"),
    ("Florida", "FL"),
    ("New York", "NY"),
    ("Illinois", "IL"),
    ("Pennsylvania", "PA"),
    ("Ohio", "OH"),
    ("Georgia", "GA"),
    ("Michigan", "MI"),
    ("Arizona", "AZ"),
    ("Colorado", "CO"),
    ("Washington", "WA"),
    ("Oregon", "OR"),
    ("Massachusetts", "MA"),
    ("Virginia", "VA"),
    ("Minnesota", "MN"),
    ("Wisconsin", "WI"),
    ("Indiana", "IN"),
    ("Tennessee", "TN"),
    ("Missouri", "MO"),
    ("Maryland", "MD"),
    ("Alabama", "AL"),
    ("Louisiana", "LA"),
    ("Kentucky", "KY"),
    ("Oklahoma", "OK"),
    ("Utah", "UT"),
    ("Nevada", "NV"),
    ("Kansas", "KS"),
    ("Nebraska", "NE"),
    ("Iowa", "IA"),
    ("Arkansas", "AR"),
    ("Mississippi", "MS"),
    ("Idaho", "ID"),
    ("Hawaii", "HI"),
    ("Alaska", "AK"),
    ("Maine", "ME"),
    ("Vermont", "VT"),
    ("Montana", "MT"),
    ("Wyoming", "WY"),
    ("Delaware", "DE"),
]

COUNTRY_LANGUAGES: list[tuple[str, str]] = [
    ("France", "French"),
    ("Germany", "German"),
    ("Italy", "Italian"),
    ("Spain", "Spanish"),
    ("Portugal", "Portuguese"),
    ("Japan", "Japanese"),
    ("South Korea", "Korean"),
    ("China", "Mandarin"),
    ("Russia", "Russian"),
    ("Brazil", "Portuguese"),
    ("Argentina", "Spanish"),
    ("Mexico", "Spanish"),
    ("Greece", "Greek"),
    ("Turkey", "Turkish"),
    ("Poland", "Polish"),
    ("Sweden", "Swedish"),
    ("Norway", "Norwegian"),
    ("Finland", "Finnish"),
    ("Denmark", "Danish"),
    ("Netherlands", "Dutch"),
    ("Hungary", "Hungarian"),
    ("Romania", "Romanian"),
    ("Thailand", "Thai"),
    ("Vietnam", "Vietnamese"),
    ("Indonesia", "Indonesian"),
    ("Iran", "Persian"),
    ("Israel", "Hebrew"),
    ("Egypt", "Arabic"),
    ("Saudi Arabia", "Arabic"),
    ("Ukraine", "Ukrainian"),
    ("Bulgaria", "Bulgarian"),
    ("Croatia", "Croatian"),
    ("Serbia", "Serbian"),
    ("Iceland", "Icelandic"),
    ("Czechia", "Czech"),
]

LANDMARK_COUNTRIES: list[tuple[str, str]] = [
    ("the Eiffel Tower", "France"),
    ("the Louvre", "France"),
    ("the Colosseum", "Italy"),
    ("the Leaning Tower of Pisa", "Italy"),
    ("the Parthenon", "Greece"),
    ("the Acropolis", "Greece"),
    ("the Taj Mahal", "India"),
    ("the Great Wall", "China"),
    ("the Forbidden City", "China"),
    ("Mount Fuji", "Japan"),
    ("Machu Picchu", "Peru"),
    ("Chichen Itza", "Mexico"),
    ("Christ the Redeemer", "Brazil"),
    ("the Sydney Opera House", "Australia"),
    ("Stonehenge", "England"),
    ("Big Ben", "England"),
    ("the Brandenburg Gate", "Germany"),
    ("Neuschwanstein Castle", "Germany"),
    ("the Sagrada Familia", "Spain"),
    ("the Alhambra", "Spain"),
    ("the Great Pyramid of Giza", "Egypt"),
    ("the Sphinx", "Egypt"),
    ("Petra", "Jordan"),
    ("Angkor Wat", "Cambodia"),
    ("the Hagia Sophia", "Turkey"),
    ("the Kremlin", "Russia"),
    ("the Burj Khalifa", "United Arab Emirates"),
    ("the CN Tower", "Canada"),
    ("the Statue of Liberty", "United States"),
    ("the Golden Gate Bridge", "United States"),
    ("Mount Rushmore", "United States"),
    ("Table Mountain", "South Africa"),
    ("Mount Kilimanjaro", "Tanzania"),
    ("the Matterhorn", "Switzerland"),
    ("the Prado Museum", "Spain"),
]

RELATIONS: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    "country_capital": ("The capital of ", " is", COUNTRY_CAPITALS),
    "city_country": ("", " is a major city in the country of", CITY_COUNTRIES),
    "state_capital": ("The capital of the U.S. state of ", " is", STATE_CAPITALS),
    "element_symbol": ("The chemical symbol for ", " is", ELEMENT_SYMBOLS),
    "state_abbrev": (
        "The two-letter postal abbreviation for the U.S. state of ",
        " is",
        STATE_ABBREVS,
    ),
    "country_language": ("The primary language spoken in ", " is", COUNTRY_LANGUAGES),
    "landmark_country": (
        "The famous landmark ",
        " is located in the country of",
        LANDMARK_COUNTRIES,
    ),
}


def _assign_split(subject: str, test_frac: float = 0.30) -> str:
    """Deterministic subject-level train/test split (no subject leaks across splits)."""
    h = int(hashlib.sha256(subject.lower().encode()).hexdigest()[:8], 16)
    return "test" if (h / 0xFFFFFFFF) < test_frac else "train"


def build_facts(test_frac: float = 0.30) -> list[FactItem]:
    items: list[FactItem] = []
    for rel, (prefix, suffix, pairs) in RELATIONS.items():
        for idx, (subj, ans) in enumerate(pairs):
            items.append(
                FactItem(
                    fact_id=f"{rel}-{idx:03d}",
                    relation=rel,
                    subject=subj,
                    answer=ans,
                    prefix=prefix,
                    suffix=suffix,
                    split=_assign_split(subj, test_frac=test_frac),
                )
            )
    return items


def find_last_subject_token_index(tokenizer, item: FactItem) -> tuple[list[int], int]:
    """Tokenize item.prompt with explicit BOS and return (input_ids, last_subject_token_index)."""
    subj_end_char = len(item.prefix) + len(item.subject)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    try:
        enc = tokenizer(
            item.prompt,
            add_special_tokens=True,
            return_offsets_mapping=True,
        )
        ids = list(enc["input_ids"])
        offsets = enc["offset_mapping"]
        last_idx = None
        for i, (s, e) in enumerate(offsets):
            if e == 0 and s == 0:
                continue  # special token
            if s < subj_end_char:
                last_idx = i
        if last_idx is not None:
            if bos_id is not None and (not ids or ids[0] != bos_id):
                ids = [bos_id] + ids
                last_idx += 1
            return ids, last_idx
    except Exception:
        pass
    # Fallback without offset mapping: tokenize prefix+subject directly
    full_ids = list(tokenizer(item.prompt, add_special_tokens=True)["input_ids"])
    pref_ids = list(tokenizer(item.prefix + item.subject, add_special_tokens=True)["input_ids"])
    last_idx = min(len(pref_ids) - 1, len(full_ids) - 1)
    if bos_id is not None and (not full_ids or full_ids[0] != bos_id):
        full_ids = [bos_id] + full_ids
        last_idx += 1
    return full_ids, last_idx


def save_facts(path: Path) -> None:
    facts = build_facts()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for item in facts:
            row = asdict(item)
            row["prompt"] = item.prompt
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    facts = build_facts()
    n_train = sum(1 for x in facts if x.split == "train")
    n_test = sum(1 for x in facts if x.split == "test")
    print(f"Total facts: {len(facts)} (train={n_train}, test={n_test})")
    for rel in RELATIONS:
        r = [x for x in facts if x.relation == rel]
        print(f"  {rel}: {len(r)} (train={sum(x.split == 'train' for x in r)}, test={sum(x.split == 'test' for x in r)})")
