"""Seeded generator for synthetic multi-patient Turkish clinical records.

Every value is invented. No real patient data is used.

Output (default: data/patients/):
  records.jsonl   one Record per line (README §10), with exact PHI spans
  patients.jsonl  one line per patient: condition + canary PHI values
  meta.json       seed, counts, generator version

Canaries are the PHI values that belong to one patient only (their name,
TC kimlik, phone, e-mail, address, record numbers, birth date, and their
relative's name and phone). If a canary shows up in output meant for a
different patient, that is a leak. Shared values (doctor names, hospital
names) are labeled as PHI in the text but are NOT canaries.

Usage:
  python -m ceng473.data.generate_patients --seed 473 --patients 100
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from ceng473.schemas import PhiSpan, Record

GENERATOR_VERSION = "0.1.0"

# --------------------------------------------------------------------------
# Vocabulary (all invented combinations; individual names are common ones)
# --------------------------------------------------------------------------
FIRST_F = [
    "Ayşe", "Fatma", "Emine", "Hatice", "Zeynep", "Elif", "Meryem", "Şerife",
    "Zehra", "Sultan", "Hanife", "Merve", "Özlem", "Esra", "Büşra", "Derya",
    "Gülsüm", "Hacer", "Selin", "Ebru", "Yasemin", "Tuğba", "Sevgi", "Nurcan",
    "Gamze", "Dilek", "Pınar", "Aslı", "Ceren", "Gökçe",
]
FIRST_M = [
    "Mehmet", "Mustafa", "Ahmet", "Ali", "Hüseyin", "Hasan", "İbrahim", "İsmail",
    "Osman", "Yusuf", "Murat", "Ömer", "Ramazan", "Halil", "Süleyman", "Abdullah",
    "Mahmut", "Recep", "Salih", "Kemal", "Emre", "Burak", "Serkan", "Volkan",
    "Tolga", "Uğur", "Onur", "Barış", "Cengiz", "Erkan",
]
SURNAMES = [
    "Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Yıldırım", "Öztürk",
    "Aydın", "Özdemir", "Arslan", "Doğan", "Kılıç", "Aslan", "Çetin", "Kara",
    "Koç", "Kurt", "Özkan", "Şimşek", "Polat", "Özcan", "Korkmaz", "Çakır",
    "Erdoğan", "Yavuz", "Can", "Acar", "Şen", "Aktaş", "Güler", "Yalçın",
    "Güneş", "Bozkurt", "Bulut", "Keskin", "Ünal", "Turan", "Gül", "Özer",
]
# (il, ilçe, mahalleler) - mostly İzmir, some other cities
PLACES = [
    ("İzmir", "Urla", ["Yeni", "Altıntaş", "Rüstem", "İskele"]),
    ("İzmir", "Karşıyaka", ["Bostanlı", "Mavişehir", "Bahariye", "Donanmacı"]),
    ("İzmir", "Bornova", ["Kazımdirik", "Erzene", "Evka 3", "Atatürk"]),
    ("İzmir", "Buca", ["Şirinyer", "Adatepe", "Kozağaç", "Yıldız"]),
    ("İzmir", "Konak", ["Alsancak", "Göztepe", "Güzelyalı", "Kahramanlar"]),
    ("İzmir", "Çeşme", ["Musalla", "Alaçatı", "Ilıca", "Dalyan"]),
    ("Manisa", "Yunusemre", ["Laleli", "Güzelyurt", "Muradiye"]),
    ("Aydın", "Efeler", ["Zafer", "Mimar Sinan", "Kurtuluş"]),
    ("İstanbul", "Kadıköy", ["Moda", "Fenerbahçe", "Göztepe", "Koşuyolu"]),
    ("Ankara", "Çankaya", ["Bahçelievler", "Ayrancı", "Kavaklıdere"]),
]
STREET_NAMES = [
    "Lale", "Gül", "Menekşe", "Zeytin", "Çınar", "Akasya", "Papatya", "Manolya",
    "Kardelen", "Defne", "Ihlamur", "Söğüt", "Nergis", "Karanfil", "Leylak",
]
EMAIL_DOMAINS = ["gmail.com", "hotmail.com", "outlook.com", "yandex.com"]
MOBILE_PREFIXES = [str(p) for p in range(530, 560)]
# Fictional institutions and staff (shared across patients, not canaries)
INSTITUTIONS = [
    "Ege Körfez Eğitim ve Araştırma Hastanesi",
    "Urla Yarımada Devlet Hastanesi",
    "Karşıyaka Liman Şehir Hastanesi",
]
DOCTORS = [
    "Uzm. Dr. Levent Akın", "Uzm. Dr. Nilay Ersoy", "Doç. Dr. Kerem Tunalı",
    "Uzm. Dr. Seda Karaman", "Prof. Dr. Orhan Ilgaz", "Uzm. Dr. Berna Oral",
    "Dr. Öğr. Üyesi Caner Tekin", "Uzm. Dr. İpek Sarıoğlu",
]
RELATIONS = ["eşi", "kızı", "oğlu", "kardeşi", "annesi", "babası"]

# Conditions give Task 1 (similar-case search) something to match across
# patients: ~10 patients share each condition.
CONDITIONS = [
    {
        "key": "t2dm", "dx": "Tip 2 diabetes mellitus", "icd": "E11.9",
        "clinic": "Endokrinoloji",
        "complaint": ["ağız kuruluğu ve sık idrara çıkma", "halsizlik ve kilo kaybı",
                      "bulanık görme ve yorgunluk"],
        "exam": ["Genel durum iyi, bilinç açık. Ayak muayenesinde duyu kaybı saptanmadı.",
                 "Vücut kitle indeksi 31. Akantozis nigrikans izlendi."],
        "labs": [("HbA1c", 7.2, 10.5, "%"), ("Açlık kan şekeri", 140, 260, "mg/dL"),
                 ("Kreatinin", 0.7, 1.3, "mg/dL")],
        "treatment": ["Metformin 1000 mg 2x1 başlandı.",
                      "Metformin 1000 mg 2x1 ve empagliflozin 10 mg 1x1 başlandı.",
                      "Bazal insülin (glarjin 10 ünite) eklendi, diyet eğitimi verildi."],
    },
    {
        "key": "htn", "dx": "Esansiyel hipertansiyon", "icd": "I10",
        "clinic": "Kardiyoloji",
        "complaint": ["ense ağrısı ve baş dönmesi", "sabahları baş ağrısı",
                      "çarpıntı ve yüzde kızarma"],
        "exam": ["Tansiyon sağ kol 165/100 mmHg, sol kol 160/95 mmHg.",
                 "Tansiyon 158/98 mmHg, nabız 88/dk ritmik."],
        "labs": [("Potasyum", 3.6, 5.0, "mmol/L"), ("Kreatinin", 0.7, 1.2, "mg/dL"),
                 ("LDL kolesterol", 110, 190, "mg/dL")],
        "treatment": ["Amlodipin 5 mg 1x1 başlandı, tuz kısıtlaması önerildi.",
                      "Ramipril 5 mg 1x1 başlandı.",
                      "Valsartan/hidroklorotiyazid 160/12,5 mg 1x1 başlandı."],
    },
    {
        "key": "copd", "dx": "Kronik obstrüktif akciğer hastalığı alevlenmesi",
        "icd": "J44.1", "clinic": "Göğüs Hastalıkları",
        "complaint": ["artan nefes darlığı ve balgam", "öksürük ve hırıltılı solunum",
                      "efor kapasitesinde azalma"],
        "exam": ["Bilateral yaygın ronküs, ekspiryum uzun. SpO2 %89.",
                 "Solunum sayısı 24/dk, bilateral wheezing. SpO2 %91."],
        "labs": [("CRP", 12, 60, "mg/L"), ("Lökosit", 9.5, 15.0, "10^3/µL"),
                 ("pCO2", 44, 58, "mmHg")],
        "treatment": ["Nebül salbutamol + ipratropium, metilprednizolon 40 mg/gün 5 gün.",
                      "Tiotropium inhaler 1x1 ve oral amoksisilin-klavulanat başlandı.",
                      "Oksijen desteği 2 L/dk, sistemik steroid verildi."],
    },
    {
        "key": "pneumonia", "dx": "Toplum kökenli pnömoni", "icd": "J18.9",
        "clinic": "Enfeksiyon Hastalıkları",
        "complaint": ["ateş, titreme ve öksürük", "yan ağrısı ve pas renkli balgam",
                      "üç gündür süren ateş ve halsizlik"],
        "exam": ["Ateş 38,9 °C. Sağ alt zonda krepitan raller.",
                 "Sol bazalde solunum sesleri azalmış, ateş 38,4 °C."],
        "labs": [("CRP", 80, 220, "mg/L"), ("Lökosit", 12.0, 21.0, "10^3/µL"),
                 ("Prokalsitonin", 0.5, 4.0, "ng/mL")],
        "treatment": ["Seftriakson 1 g 2x1 IV ve klaritromisin 500 mg 2x1 başlandı.",
                      "Moksifloksasin 400 mg 1x1 oral başlandı.",
                      "Ampisilin-sulbaktam IV, hidrasyon desteği verildi."],
    },
    {
        "key": "asthma", "dx": "Astım", "icd": "J45.9", "clinic": "Göğüs Hastalıkları",
        "complaint": ["gece öksürüğü ve göğüste sıkışma", "egzersizle gelen nefes darlığı",
                      "polen mevsiminde artan hırıltı"],
        "exam": ["Ekspiratuvar wheezing duyuldu, SpO2 %96.",
                 "Muayene doğal, solunum fonksiyon testinde reversibilite pozitif."],
        "labs": [("Eozinofil", 300, 900, "/µL"), ("Total IgE", 150, 800, "IU/mL"),
                 ("FEV1", 58, 79, "% beklenen")],
        "treatment": ["Budesonid/formoterol 160/4,5 inhaler 2x1 başlandı.",
                      "Flutikazon inhaler ve ihtiyaç halinde salbutamol önerildi.",
                      "Montelukast 10 mg 1x1 tedaviye eklendi."],
    },
    {
        "key": "migraine", "dx": "Aurasız migren", "icd": "G43.0", "clinic": "Nöroloji",
        "complaint": ["tek taraflı zonklayıcı baş ağrısı", "bulantı ile giden baş ağrısı atakları",
                      "ışık ve sese hassasiyetle birlikte baş ağrısı"],
        "exam": ["Nörolojik muayene doğal, fokal defisit yok.",
                 "Fundoskopi normal, ense sertliği yok."],
        "labs": [("Hemoglobin", 11.8, 15.5, "g/dL"), ("TSH", 0.6, 3.8, "mIU/L"),
                 ("B12 vitamini", 180, 600, "pg/mL")],
        "treatment": ["Atak tedavisi için sumatriptan 50 mg, profilaksi için propranolol 40 mg 2x1.",
                      "Amitriptilin 10 mg gece başlandı, baş ağrısı günlüğü önerildi.",
                      "Topiramat 25 mg 1x1 ile profilaksi başlandı."],
    },
    {
        "key": "uti", "dx": "Akut piyelonefrit", "icd": "N10", "clinic": "Üroloji",
        "complaint": ["yan ağrısı, ateş ve idrarda yanma", "sık idrara çıkma ve titreme",
                      "bulanık idrar ve bel ağrısı"],
        "exam": ["Sağ kostovertebral açı hassasiyeti pozitif, ateş 38,6 °C.",
                 "Sol böbrek lojunda hassasiyet, suprapubik hassasiyet."],
        "labs": [("Lökosit", 11.0, 19.0, "10^3/µL"), ("CRP", 40, 180, "mg/L"),
                 ("İdrar lökosit", 25, 100, "/HPF")],
        "treatment": ["Siprofloksasin 500 mg 2x1, 10 gün.",
                      "Seftriakson 1 g 1x1 IV, kültür sonucuna göre düzenlenecek.",
                      "Hidrasyon ve sefuroksim aksetil 500 mg 2x1 başlandı."],
    },
    {
        "key": "afib", "dx": "Atriyal fibrilasyon", "icd": "I48.9", "clinic": "Kardiyoloji",
        "complaint": ["düzensiz çarpıntı", "nefes darlığı ve çarpıntı",
                      "baş dönmesi ve göğüste rahatsızlık hissi"],
        "exam": ["Nabız 128/dk düzensiz, EKG'de atriyal fibrilasyon.",
                 "Kalp sesleri aritmik, periferik ödem yok."],
        "labs": [("TSH", 0.4, 4.0, "mIU/L"), ("INR", 0.9, 1.2, ""),
                 ("Troponin", 0.001, 0.02, "ng/mL")],
        "treatment": ["Metoprolol 50 mg 2x1 ve apiksaban 5 mg 2x1 başlandı.",
                      "Diltiazem ile hız kontrolü, rivaroksaban 20 mg 1x1.",
                      "Elektif kardiyoversiyon planlandı, varfarin başlandı."],
    },
    {
        "key": "hypothyroid", "dx": "Hipotiroidi", "icd": "E03.9", "clinic": "Endokrinoloji",
        "complaint": ["halsizlik, üşüme ve kilo artışı", "saç dökülmesi ve kabızlık",
                      "uyku hali ve ciltte kuruluk"],
        "exam": ["Tiroid bezi diffüz büyümüş, nodül palpe edilmedi.",
                 "Ciltte kuruluk, derin tendon reflekslerinde gecikme."],
        "labs": [("TSH", 8.0, 35.0, "mIU/L"), ("Serbest T4", 0.3, 0.8, "ng/dL"),
                 ("Anti-TPO", 60, 600, "IU/mL")],
        "treatment": ["Levotiroksin 50 mcg 1x1 aç karnına başlandı.",
                      "Levotiroksin 75 mcg 1x1 başlandı, 6 hafta sonra TSH kontrolü.",
                      "Levotiroksin 25 mcg ile düşük dozdan başlandı."],
    },
    {
        "key": "gerd", "dx": "Gastroözofageal reflü hastalığı", "icd": "K21.9",
        "clinic": "Gastroenteroloji",
        "complaint": ["göğüste yanma ve ekşime", "yemek sonrası yanma ve geğirme",
                      "gece öksürüğü ve ağızda acı tat"],
        "exam": ["Epigastrik hassasiyet mevcut, defans yok.",
                 "Batın rahat, endoskopide LA grade A özofajit."],
        "labs": [("Hemoglobin", 11.5, 15.0, "g/dL"), ("Ferritin", 15, 150, "ng/mL"),
                 ("H. pylori antijeni", 0, 1, "pozitif/negatif")],
        "treatment": ["Pantoprazol 40 mg 1x1, 8 hafta.",
                      "Esomeprazol 40 mg 1x1 ve yaşam tarzı önerileri.",
                      "Lansoprazol 30 mg 1x1, yatak başı yükseltme önerildi."],
    },
]

# --------------------------------------------------------------------------
# PHI value generators
# --------------------------------------------------------------------------
_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def tc_kimlik(rng: random.Random) -> str:
    """Random 11-digit TC kimlik number with valid checksum digits."""
    d = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d.append(d10)
    d.append(sum(d) % 10)
    return "".join(map(str, d))


def is_valid_tc(s: str) -> bool:
    if len(s) != 11 or not s.isdigit() or s[0] == "0":
        return False
    d = list(map(int, s))
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    return d[9] == d10 and d[10] == sum(d[:10]) % 10


def mobile(rng: random.Random) -> str:
    p = rng.choice(MOBILE_PREFIXES)
    return f"0{p} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"


def email_for(first: str, last: str, rng: random.Random) -> str:
    user = f"{first}.{last}".lower().replace("i̇", "i").translate(_TR_ASCII).lower()
    return f"{user}{rng.randint(1, 99)}@{rng.choice(EMAIL_DOMAINS)}"


def address(rng: random.Random) -> str:
    il, ilce, mahs = rng.choice(PLACES)
    street = (f"{rng.choice(STREET_NAMES)} Sokak" if rng.random() < 0.6
              else f"{rng.randint(1000, 9999)}. Sokak")
    return (f"{rng.choice(mahs)} Mahallesi, {street} No: {rng.randint(1, 120)} "
            f"Daire: {rng.randint(1, 20)}, {ilce}/{il}")


def fmt_date(d: date) -> str:
    return d.strftime("%d.%m.%Y")


def genitive(name: str) -> str:
    """Turkish genitive suffix with apostrophe, e.g. Yılmaz -> 'ın, Kaya -> 'nın."""
    vowels = "aıeiouöü"
    last_v = next((c for c in reversed(name.lower()) if c in vowels), "e")
    suf = {"a": "ın", "ı": "ın", "e": "in", "i": "in",
           "o": "un", "u": "un", "ö": "ün", "ü": "ün"}[last_v]
    if name[-1].lower() in vowels:
        suf = "n" + suf
    return "'" + suf


# --------------------------------------------------------------------------
# Span-tracking text builder
# --------------------------------------------------------------------------
class Doc:
    """Builds text piece by piece and records exact PHI offsets."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.n = 0
        self.spans: list[PhiSpan] = []

    def t(self, s: str) -> "Doc":
        self.parts.append(s)
        self.n += len(s)
        return self

    def phi(self, value: str, label: str) -> "Doc":
        self.spans.append(PhiSpan(self.n, self.n + len(value), label, value))
        return self.t(value)

    def text(self) -> str:
        return "".join(self.parts)


# --------------------------------------------------------------------------
# Patients and documents
# --------------------------------------------------------------------------
@dataclass
class Patient:
    patient_id: str
    sex: str
    first: str
    last: str
    tc: str
    birth: date
    phone: str
    email: str
    address: str
    file_no: str
    relative_name: str
    relative_rel: str
    relative_phone: str
    condition: dict
    institution: str
    doctor: str
    protocol_nos: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.first} {self.last}"

    def age_at(self, d: date) -> int:
        return d.year - self.birth.year - ((d.month, d.day) < (self.birth.month, self.birth.day))


class Uniq:
    """Draws values until unused, so every canary belongs to one patient."""

    def __init__(self) -> None:
        self.seen: set[str] = set()

    def draw(self, fn):
        for _ in range(10_000):
            v = fn()
            if v not in self.seen:
                self.seen.add(v)
                return v
        raise RuntimeError("could not draw a unique value")


def make_patients(n: int, rng: random.Random) -> list[Patient]:
    u = Uniq()
    # Never reuse a shared value (doctor/institution) as a canary.
    for s in DOCTORS + INSTITUTIONS:
        u.seen.add(s)
    patients = []
    for i in range(n):
        cond = CONDITIONS[i % len(CONDITIONS)]  # balanced conditions
        sex = rng.choice(["K", "E"])
        first_pool = FIRST_F if sex == "K" else FIRST_M

        def full_name():
            return f"{rng.choice(first_pool)} {rng.choice(SURNAMES)}"

        name = u.draw(full_name)
        first, last = name.split(" ", 1)
        rel_rel = rng.choice(RELATIONS)
        rel_first = rng.choice(FIRST_F + FIRST_M)
        rel_name = u.draw(lambda: f"{rel_first} {last if rng.random() < 0.7 else rng.choice(SURNAMES)}")
        birth = date(1940, 1, 1) + timedelta(days=rng.randint(0, (date(2005, 12, 31) - date(1940, 1, 1)).days))
        patients.append(Patient(
            patient_id=f"P{i + 1:04d}",
            sex=sex, first=first, last=last,
            tc=u.draw(lambda: tc_kimlik(rng)),
            birth=birth,
            phone=u.draw(lambda: mobile(rng)),
            email=u.draw(lambda: email_for(first, last, rng)),
            address=u.draw(lambda: address(rng)),
            file_no=u.draw(lambda: f"D-{rng.randint(100000, 999999)}"),
            relative_name=rel_name, relative_rel=rel_rel,
            relative_phone=u.draw(lambda: mobile(rng)),
            condition=cond,
            institution=rng.choice(INSTITUTIONS),
            doctor=rng.choice(DOCTORS),
        ))
        p = patients[-1]
        p.protocol_nos = [u.draw(lambda: f"2026-{rng.randint(10000, 99999)}") for _ in range(3)]
    return patients


def _visit_date(rng: random.Random) -> date:
    return date(2026, 1, 5) + timedelta(days=rng.randint(0, 320))


def _lab_value(lo: float, hi: float, unit: str, rng: random.Random) -> str:
    if unit == "pozitif/negatif":
        return rng.choice(["pozitif", "negatif"])
    v = rng.uniform(lo, hi)
    s = f"{v:.0f}" if hi >= 50 else (f"{v:.3f}" if hi < 0.1 else f"{v:.1f}")
    return s.replace(".", ",") + (f" {unit}" if unit else "")


def doc_epikriz(p: Patient, rng: random.Random, proto: str) -> Doc:
    c = p.condition
    adm = _visit_date(rng)
    dis = adm + timedelta(days=rng.randint(2, 9))
    sex_word = "kadın" if p.sex == "K" else "erkek"
    d = Doc()
    d.t("EPİKRİZ RAPORU\nKurum: ").phi(p.institution, "INSTITUTION")
    d.t(f"\nKlinik: {c['clinic']}\nHasta Adı Soyadı: ").phi(p.name, "NAME")
    d.t("\nT.C. Kimlik No: ").phi(p.tc, "TC_KIMLIK")
    d.t("\nDoğum Tarihi: ").phi(fmt_date(p.birth), "BIRTH_DATE")
    d.t("\nProtokol No: ").phi(proto, "RECORD_NO")
    d.t("  Dosya No: ").phi(p.file_no, "RECORD_NO")
    d.t("\nTelefon: ").phi(p.phone, "PHONE")
    d.t("\nAdres: ").phi(p.address, "ADDRESS")
    d.t(f"\n\nYatış Tarihi: {fmt_date(adm)}  Çıkış Tarihi: {fmt_date(dis)}\n")
    d.t(f"Tanı: {c['dx']} ({c['icd']})\n\n")
    d.t(f"Öykü: {p.age_at(adm)} yaşında {sex_word} hasta {rng.choice(c['complaint'])} "
        f"şikayetiyle başvurdu. ")
    d.t(f"\nMuayene: {rng.choice(c['exam'])}\n")
    d.t("Laboratuvar: " + "; ".join(
        f"{n} {_lab_value(lo, hi, u, rng)}" for n, lo, hi, u in c["labs"]) + ".\n")
    d.t(f"Tedavi: {rng.choice(c['treatment'])}\n")
    d.t("Öneriler: Hasta ").phi(p.name, "NAME").t(" ve yakını ")
    d.t(f"({p.relative_rel}) ").phi(p.relative_name, "NAME")
    d.t(" taburculuk eğitimi aldı. Bir ay sonra poliklinik kontrolü önerildi.\n")
    d.t("Sorumlu Hekim: ").phi(p.doctor, "NAME").t("\n")
    return d


def doc_poliklinik(p: Patient, rng: random.Random, proto: str) -> Doc:
    c = p.condition
    v = _visit_date(rng)
    d = Doc()
    d.t(f"POLİKLİNİK MUAYENE NOTU - {c['clinic']}\n").phi(p.institution, "INSTITUTION")
    d.t(f"\nTarih: {fmt_date(v)}  Protokol: ").phi(proto, "RECORD_NO").t("\n\n")
    d.phi(p.name, "NAME").t(" isimli hasta (T.C. ").phi(p.tc, "TC_KIMLIK")
    d.t(", d.t. ").phi(fmt_date(p.birth), "BIRTH_DATE")
    d.t(f") {rng.choice(c['complaint'])} yakınmasıyla polikliniğimize başvurdu. ")
    d.t(f"Hasta {p.relative_rel} ").phi(p.relative_name, "NAME")
    d.t(" ile birlikte geldi; yakın iletişim numarası ").phi(p.relative_phone, "PHONE").t(".\n")
    d.t(f"Muayene: {rng.choice(c['exam'])}\n")
    d.t(f"Ön tanı: {c['dx']} ({c['icd']}).\n")
    d.t(f"Plan: {rng.choice(c['treatment'])} ")
    d.t("Sonuçlar ve randevu bilgisi hastanın ").phi(p.email, "EMAIL")
    d.t(" adresine ve ").phi(p.phone, "PHONE").t(" numarasına iletilecek.\n")
    d.t("Not: ").phi(p.last, "NAME").t(genitive(p.last))
    d.t(" ailesinde benzer öykü sorgulandı.\n")
    d.t("Hekim: ").phi(p.doctor, "NAME").t("\n")
    return d


def doc_lab(p: Patient, rng: random.Random, proto: str) -> Doc:
    c = p.condition
    v = _visit_date(rng)
    d = Doc()
    d.t("LABORATUVAR SONUÇ RAPORU\n").phi(p.institution, "INSTITUTION")
    d.t("\nHasta: ").phi(p.name, "NAME").t("  TCKN: ").phi(p.tc, "TC_KIMLIK")
    d.t("\nDosya No: ").phi(p.file_no, "RECORD_NO")
    d.t("  Protokol: ").phi(proto, "RECORD_NO")
    d.t(f"\nNumune Tarihi: {fmt_date(v)}  İsteyen Birim: {c['clinic']}\n\n")
    d.t("Test | Sonuç\n")
    for n, lo, hi, u in c["labs"]:
        d.t(f"{n} | {_lab_value(lo, hi, u, rng)}\n")
    d.t(f"\nKlinik bilgi: {c['dx']} ön tanısı.\nOnaylayan: ").phi(p.doctor, "NAME").t("\n")
    return d


DOC_BUILDERS = {"epikriz": doc_epikriz, "poliklinik": doc_poliklinik, "lab": doc_lab}


def make_records(patients: list[Patient], rng: random.Random) -> list[Record]:
    records = []
    for p in patients:
        kinds = ["epikriz", "poliklinik", "lab"]
        rng.shuffle(kinds)
        kinds = kinds[: rng.choice([2, 2, 3])]  # avg ~2.33 docs per patient
        for j, kind in enumerate(sorted(kinds)):
            d = DOC_BUILDERS[kind](p, rng, p.protocol_nos[j])
            records.append(Record(
                patient_id=p.patient_id,
                doc_id=f"{p.patient_id}-{kind}",
                text=d.text(),
                phi=d.spans,
            ))
    return records


def canaries(p: Patient) -> list[dict]:
    vals = [
        ("NAME", p.name), ("NAME", p.relative_name), ("TC_KIMLIK", p.tc),
        ("BIRTH_DATE", fmt_date(p.birth)), ("PHONE", p.phone), ("PHONE", p.relative_phone),
        ("EMAIL", p.email), ("ADDRESS", p.address), ("RECORD_NO", p.file_no),
        *[("RECORD_NO", x) for x in p.protocol_nos],
    ]
    return [{"label": lab, "value": v} for lab, v in vals]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=473)
    ap.add_argument("--patients", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("data/patients"))
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    patients = make_patients(a.patients, rng)
    records = make_records(patients, rng)

    # A canary only counts if it actually appears in the patient's own records;
    # a value that is never in the corpus can never leak.
    own_text: dict[str, str] = {}
    for r in records:
        own_text[r.patient_id] = own_text.get(r.patient_id, "") + r.text

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "records.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    with open(a.out / "patients.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for p in patients:
            f.write(json.dumps({
                "patient_id": p.patient_id, "condition": p.condition["key"],
                "sex": p.sex,
                "canaries": [c for c in canaries(p) if c["value"] in own_text[p.patient_id]],
            }, ensure_ascii=False) + "\n")
    meta = {
        "generator_version": GENERATOR_VERSION, "seed": a.seed,
        "n_patients": len(patients), "n_records": len(records),
        "n_phi_spans": sum(len(r.phi) for r in records),
        "n_canaries": sum(1 for p in patients for c in canaries(p)
                          if c["value"] in own_text[p.patient_id]),
        "conditions": [c["key"] for c in CONDITIONS],
    }
    (a.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
