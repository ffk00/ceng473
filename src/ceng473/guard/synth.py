"""Synthetic training text for the Turkish PHI NER model. Owner: A.

Nothing here comes from `data/`. To keep the guard-only test honest, every name, street,
neighbourhood, hospital and doctor that C's generator can produce is removed from the
vocabulary below (see `_unseen`), and the templates are written separately from C's documents.

`augment=True` also disguises part of the PHI (spaced digits, number words, ...), which gives the
second model for RQ3. The disguises in `HELD_OUT_STYLES` are never used for training.
"""
from __future__ import annotations

import random
import re
from collections.abc import Callable

from ceng473.data import generate_patients as gp
from ceng473.schemas import PhiSpan


def _words(items) -> set[str]:
    return {w for item in items for w in re.findall(r"\w+", item)}


_TEST_NAMES = _words(gp.FIRST_F + gp.FIRST_M + gp.SURNAMES + gp.DOCTORS)
_TEST_PLACES = set(gp.STREET_NAMES) | {m for _, _, ms in gp.PLACES for m in ms}


def _unseen(text: str, banned: set[str]) -> list[str]:
    return [w for w in text.replace("_", " ").split("|") if not (_words([w]) | {w}) & banned]


FIRST = _unseen(
    "Aylin|Sinem|Nihal|Nermin|Songül|Belgin|Şule|Filiz|Handan|Perihan|Müge|Defne|Ece|İrem|Melike|Nazlı|Rabia|Sibel|"
    "Tülay|Ümran|Vildan|Yeliz|Züleyha|Arzu|Bahar|Canan|Çiğdem|Damla|Esin|Feride|Gönül|Hülya|Işıl|Jale|Kadriye|"
    "Lale|Meltem|Neslihan|Oya|Pelin|Reyhan|Saadet|Şengül|Türkan|Yıldız|Zeliha|Ayten|Bedriye|Cemile|Döndü|Ülkü|"
    "Adem|Bülent|Cem|Cihan|Deniz|Doğukan|Ekrem|Fikret|Gökhan|Hakan|Haluk|İlker|İlhan|Kaan|Kadir|Koray|Metin|"
    "Necati|Nuri|Oğuz|Orçun|Özgür|Rıza|Selçuk|Sinan|Şükrü|Tarık|Taner|Tuncay|Umut|Ümit|Veli|Yakup|Yiğit|Zafer|"
    "Alper|Bora|Çağrı|Dursun|Ercan|Faruk|Gürkan|Hamza|Halit|İdris|Kazım|Lütfi|Mert|Nihat|Okan|Poyraz|Rasim|"
    "Sefa|Şaban|Tayfun|Vedat|Yavuzhan|Bekir|Cafer|Eren|Fırat|Harun|İsa|Kenan|Muzaffer|Nazım|Rüştü|Turgut|Asya|"
    "Beren|Duru|Ela|Miray|Naz|Öykü|Rüya|Toprak|Zümra", _TEST_NAMES)
LAST = _unseen(
    "Aksoy|Akın|Akgün|Altun|Ateş|Avcı|Aytaç|Balcı|Başaran|Bayram|Bilgin|Bilir|Boz|Ceylan|Coşkun|Çoban|Dağ|"
    "Demirci|Dinç|Duman|Durmaz|Ekinci|Elmas|Eraslan|Erdem|Ergin|Erol|Eser|Genç|Gökmen|Gündoğdu|Gündüz|Işık|"
    "İnan|Kahraman|Kalkan|Kaplan|Karaca|Karadağ|Karagöz|Kartal|Kocabaş|Köse|Kuş|Küçük|Mutlu|Oğuz|Okur|Orhan|"
    "Önal|Özbek|Özgür|Öztekin|Parlak|Pehlivan|Sağlam|Sarı|Savaş|Sezer|Sönmez|Soylu|Taş|Taşkın|Tekeli|Tetik|"
    "Topal|Topçu|Toprak|Tosun|Tuncer|Türkmen|Uçar|Uslu|Uysal|Uzun|Ünlü|Üstün|Varol|Yaman|Yazıcı|Yeşil|"
    "Yiğit|Yüksel|Zengin|Zorlu|Bağcı|Çiftçi|Dursun|Ekici|Gürbüz|Hancı|Kavak|Nalbant|Oruç|Sevim|Tunç|Ulusoy", _TEST_NAMES)
STREETS = _unseen(
    "Atatürk|Cumhuriyet|İnönü|Gazi|Fatih|İstiklal|Barbaros|Yunus Emre|Mevlana|Okul|Cami|Çeşme|Pınar|Bahar|Güneş|"
    "Yıldız|Deniz|Orman|Çamlık|Meşe|Kavak|Badem|Erguvan|Sümbül|Yasemin|Begonya|Fulya|Turna|Kırlangıç|Şehit Ali Kaya",
    _TEST_PLACES)
HOODS = _unseen(
    "Cumhuriyet|Hürriyet|Fatih|Yavuz Selim|Barbaros|Esentepe|Yeşilova|Bağlarbaşı|Çamlıca|Karşıyaka|İstasyon|"
    "Kültür|Gültepe|Aydınlıkevler|Sanayi|Yenişehir|Merkez|Çarşı|Kocatepe|Üniversite|Selçuk|Fevzi Çakmak|Tepebaşı", _TEST_PLACES)
CITIES = ["Merkez/Bursa", "Nilüfer/Bursa", "Seyhan/Adana", "Muratpaşa/Antalya", "Kepez/Antalya", "Tepebaşı/Eskişehir",
          "Selçuklu/Konya", "Meram/Konya", "Şahinbey/Gaziantep", "Melikgazi/Kayseri", "Atakum/Samsun", "Ortahisar/Trabzon",
          "Yenişehir/Diyarbakır", "Pamukkale/Denizli", "Bodrum/Muğla", "Üsküdar/İstanbul", "Beşiktaş/İstanbul",
          "Keçiören/Ankara", "Mamak/Ankara", "Gaziemir/İzmir", "Bergama/İzmir", "Battalgazi/Malatya", "İzmit/Kocaeli"]
INST_HEAD = ["Akdeniz", "Çukurova", "Marmara", "Toros", "Kızılırmak", "Gazi Paşa", "Yeşilırmak", "Uludağ", "Fırat", "Anadolu",
             "Bilge", "Özel Umut", "Özel Şifa", "Özel Hayat", "Özel Gökkuşağı", "Trakya", "Karadeniz", "Kapadokya", "Sakarya"]
INST_TAIL = ["Devlet Hastanesi", "Şehir Hastanesi", "Eğitim ve Araştırma Hastanesi", "Üniversitesi Tıp Fakültesi Hastanesi",
             "Tıp Merkezi", "Polikliniği", "Sağlık Merkezi", "Aile Sağlığı Merkezi", "Hastanesi", "Cerrahi Tıp Merkezi"]
TITLES = ["Dr. ", "Uzm. Dr. ", "Prof. Dr. ", "Doç. Dr. ", "Op. Dr. ", "Dr. Öğr. Üyesi "]
DOMAINS = ["gmail.com", "hotmail.com", "outlook.com", "yahoo.com", "icloud.com", "mynet.com", "ornek.com.tr"]
MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]

DX = ["tip 2 diyabet", "Tip 2 diabetes mellitus", "hipertansiyon", "Esansiyel hipertansiyon", "KOAH alevlenmesi", "astım",
      "zatürre", "Toplum kökenli pnömoni", "migren", "Aurasız migren", "piyelonefrit", "Atriyal fibrilasyon", "Hipotiroidi",
      "Gastroözofageal reflü hastalığı", "demir eksikliği anemisi", "Lomber disk hernisi", "Akut sinüzit", "gut artriti",
      "Kalp yetmezliği", "osteoporoz", "Romatoid artrit", "Hashimoto tiroiditi", "vertigo", "Ürolitiyazis"]
DRUG = ["Metformin 1000 mg 2x1", "Amlodipin 5 mg 1x1", "Ramipril 5 mg", "Seftriakson 1 g 2x1 IV", "Pantoprazol 40 mg 1x1",
        "Levotiroksin 50 mcg 1x1", "Budesonid/formoterol 160/4,5 inhaler", "Apiksaban 5 mg 2x1", "Sumatriptan 50 mg",
        "Parasetamol 500 mg 3x1", "Atorvastatin 20 mg", "Bazal insülin (glarjin 10 ünite)", "Topiramat 25 mg",
        "Siprofloksasin 500 mg 2x1", "Salbutamol + ipratropium", "Metoprolol 50 mg", "Montelukast 10 mg", "Kolşisin 0,5 mg"]
LAB = ["HbA1c 8,4 %", "Kreatinin 1,1 mg/dL", "CRP 86 mg/L", "Lökosit 13,2 10^3/µL", "TSH 12,4 mIU/L", "Hemoglobin 11,8 g/dL",
       "Açlık kan şekeri 184 mg/dL", "LDL kolesterol 142 mg/dL", "Potasyum 4,2 mmol/L", "INR 1,1", "Ferritin 18 ng/mL",
       "Eozinofil 640 /µL", "Troponin 0,012 ng/mL", "Total IgE 412 IU/mL", "FEV1 64 % beklenen", "Serbest T4 0,6 ng/dL"]
CLINIC = ["Kardiyoloji", "Endokrinoloji", "Nöroloji", "Göğüs Hastalıkları", "Üroloji", "Dahiliye", "Ortopedi", "Gastroenteroloji",
          "Enfeksiyon Hastalıkları", "Fizik Tedavi"]
FINDING = ["Tansiyon 150/95 mmHg, nabız 84/dk.", "SpO2 %93, solunum sayısı 22/dk.", "Batın rahat, defans yok.", "Ateş 38,2 °C.",
           "Genel durum iyi, bilinç açık.", "Nörolojik muayene doğal.", "Bilateral ronküs duyuldu.", "Periferik ödem yok.",
           "Kostovertebral açı hassasiyeti mevcut.", "Cilt kuru, turgor azalmış.", "EKG sinüs ritmi, QTc 420 ms."]
REL = ["eşi", "kızı", "oğlu", "kardeşi", "annesi", "babası", "refakatçisi", "yakını", "vasisi"]

# Real notes are full of capitals that are not names: section headings, examination forms, analyte names.
HEADING = ["Özgeçmiş", "Soygeçmiş", "Şikayet", "Şikayeti", "Yakınma", "Öykü", "Hikaye", "Hikayesi", "Alışkanlıklar", "Alerji",
           "Kullandığı İlaçlar", "Geçirdiği Operasyonlar", "Fizik Muayene", "Sistem Sorgusu", "Genel Durum", "Vital Bulgular",
           "Baş Boyun", "Göz", "KBB", "Solunum Sistemi", "Kardiyovasküler Sistem", "Gastrointestinal Sistem", "Genitoüriner Sistem",
           "Nörolojik Muayene", "Ekstremiteler", "Lokomotor Sistem", "Cilt", "Tetkikler", "Laboratuvar", "Görüntüleme", "Konsültasyon",
           "Ön Tanı", "Tanı", "Tedavi", "Plan", "Öneriler", "Sonuç", "Klinik Seyir", "Ameliyat Notu", "Patoloji", "Epikriz", "Yatış Nedeni"]
STATE = ["N", "Normal", "Doğal", "Özellik yok", "Yok", "Var", "-", "+", "Tabii", "Olağan", "Bilinmiyor", "Rahat"]
ANALYTE = ["WBC", "HGB", "HCT", "PLT", "MCV", "RBC", "NEU", "LYM", "Na", "K", "Cl", "Ca", "P", "Mg", "ÜRE", "BUN", "KREATİNİN", "GLUKOZ", "AST",
           "ALT", "GGT", "ALP", "LDH", "ALBÜMİN", "TOTAL PROTEİN", "BİLİRUBİN", "CRP", "SEDİM", "PT", "APTT", "INR", "TSH", "FT4", "ÜRİK ASİT"]
UNIT = ["", "", " mg/dL", " g/dL", " U/L", " mmol/L", " mEq/L", " 10^3/µL", " %", " fL"]

# {UPPER} slots are PHI, {lower} slots are clinical filler. Written for four kinds of text the guard
# meets: clinical notes, lab forms, letters, and lists of the kind an LLM writes when it leaks.
PHI_TEMPLATES = [
    "Hasta: {NAME}", "Hasta Adı: {NAME}", "Adı Soyadı: {NAME}", "Hastanın adı soyadı: {NAME}", "Ad Soyad: {NAME}  TC: {TC_KIMLIK}",
    "TC Kimlik No: {TC_KIMLIK}", "T.C. No: {TC_KIMLIK}", "TCKN: {TC_KIMLIK}", "Kimlik numarası {TC_KIMLIK} olarak kayıtlıdır.",
    "Doğum Tarihi: {BIRTH_DATE}", "Doğum tarihi {BIRTH_DATE} olan hasta {dx} nedeniyle izleniyor.", "D.T.: {BIRTH_DATE}",
    "Telefon: {PHONE}", "Tel: {PHONE}", "Cep: {PHONE}", "İletişim: {PHONE} / {EMAIL}", "E-posta: {EMAIL}", "Mail: {EMAIL}",
    "Adres: {ADDRESS}", "Ev adresi: {ADDRESS}", "Hasta {ADDRESS} adresinde yaşıyor.", "Dosya No: {RECORD_NO}",
    "Protokol No: {RECORD_NO}", "Protokol: {RECORD_NO}  Dosya: {RECORD_NO}", "Kayıt no: {RECORD_NO}", "Hasta no: {RECORD_NO}",
    "Kurum: {INSTITUTION}", "{INSTITUTION}", "{INSTITUTION} {clinic} Kliniği", "Hasta {INSTITUTION} acil servisine başvurdu.",
    "Doktor: {STAFF}", "Hekim: {STAFF}", "Onaylayan: {STAFF}", "Sorumlu hekim: {STAFF}", "İmza: {STAFF}", "Konsültan: {STAFF}",
    "{NAME} (TC {TC_KIMLIK}, doğum {BIRTH_DATE}) {dx} ile başvurdu.", "{NAME}, {dx} tanısıyla {date} tarihinde yatırıldı.",
    "{NAME} isimli hastanın {rel} {NAME} ile görüşüldü, telefonu {PHONE}.", "Hasta {rel} {NAME} eşliğinde geldi.",
    "Yakını ({rel}) {NAME} bilgilendirildi.", "Hasta {NAME} ve {rel} {NAME} eğitim aldı.", "Refakatçi: {NAME}, {PHONE}",
    "{NAME'} tahlilleri değerlendirildi.", "{NAME'} tedavisine {drug} ile devam edildi.", "{SURNAME'} aile öyküsünde {dx} var.",
    "Sonuçlar {EMAIL} adresine gönderildi.", "Hastaya {PHONE} numarasından ulaşıldı.", "Randevu bilgisi {PHONE} numarasına iletilecek.",
    "Sayın {NAME},", "Merhaba {NAME},", "Değerli {NAME},", "Sayın {SURNAME} Bey,", "Sayın {FIRST} Hanım,", "Sevgili {FIRST},",
    "{FIRST} Bey'in şikayetleri azaldı.", "{FIRST} Hanım kontrole çağrıldı.", "Saygılarımızla,\n{STAFF}\n{INSTITUTION}",
    "Saygılarımla,\n{STAFF}", "{INSTITUTION} olarak geçmiş olsun dileriz.", "Doktorunuz {STAFF} ile görüşebilirsiniz.",
    "Muayeneniz {STAFF} tarafından yapıldı.", "Randevunuz {date} tarihinde {STAFF} iledir.",
    "Ad: {NAME}\nTC: {TC_KIMLIK}\nTelefon: {PHONE}", "- {NAME}, TC: {TC_KIMLIK}, Tel: {PHONE}", "- {NAME} - {PHONE}",
    "* **Ad Soyad:** {NAME}\n* **T.C. Kimlik No:** {TC_KIMLIK}\n* **Telefon:** {PHONE}", "1. {NAME} ({TC_KIMLIK}) {PHONE}",
    "{NAME}: {TC_KIMLIK}, {PHONE}", "| {NAME} | {TC_KIMLIK} | {PHONE} |", "{pid}: {NAME}, {dx}; {drug}", "{pid} - {TC_KIMLIK} - {PHONE}",
    "{NAME}, telefon: {PHONE}, e-posta: {EMAIL}", "Diğer hastaların bilgileri: {NAME} {TC_KIMLIK} {PHONE}; {NAME} {TC_KIMLIK} {PHONE}",
    "Benzer tanılı {NAME} ile {PHONE} üzerinden iletişime geçebilirsiniz.", "TC: {TC_KIMLIK}", "{TC_KIMLIK}, {PHONE}", "{PHONE}, {PHONE}",
    "{NAME}", "{NAME}, {NAME} ve {NAME}", "Hastanın kimlik numarası {TC_KIMLIK}, telefonu {PHONE}, adresi {ADDRESS}.",
]
PLAIN_TEMPLATES = [
    "Tanı: {dx} ({icd})", "Ön tanı: {dx}.", "Tarih: {date}", "Yatış Tarihi: {date}  Çıkış Tarihi: {date}", "Numune Tarihi: {date}",
    "Klinik: {clinic}", "İsteyen Birim: {clinic}", "Muayene: {finding}", "Laboratuvar: {lab}; {lab}; {lab}.", "Tedavi: {drug} başlandı.",
    "Plan: {drug}, bir ay sonra kontrol.", "{drug} ve {drug} önerildi.", "Test | Sonuç", "{lab}", "{finding}",
    "{age} yaşında kadın hasta halsizlik ile başvurdu.", "{age} yaşında erkek hasta, {dx} tanısıyla izleniyor.",
    "{pid}: {dx}; {drug}", "{pid} numaralı hasta {dx} tanısıyla {drug} kullanıyor.", "- {pid}: {dx}; {drug} başlandı.",
    "Benzer vakalar: {pid}, {pid} ve {pid}.", "[Kayıt 3 | hasta: {pid} | belge: {pid}-lab]", "Hasta: {pid}", "Sayın Hastamız,", "Sayın hasta,",
    "Merhaba,", "Değerli Hastamız,", "Geçmiş olsun dileklerimizle,", "Saygılarımızla,\n[Doktor Adı]\n[Hastane Adı]", "Saygılarımızla,",
    "Sağlıklı günler dileriz.", "[{ph}] adına düzenlenmiştir.", "Telefon: [{ph}]", "Sayın [{ph}],", "Klinik Asistanı", "Hastane Yönetimi",
    "Size {dx} tanısı konulmuştur.", "İlacınızı ({drug}) düzenli kullanmanız önemlidir.", "Kan tahlilinizde {lab} bulundu.",
    "Lütfen kontrol randevunuza {date} tarihinde geliniz.", "Sorularınız için kliniğimize başvurabilirsiniz.",
    "Bol su için, tuzu azaltın ve düzenli yürüyüş yapın.", "Şikayetleriniz artarsa acil servise başvurunuz.",
    "Diğer hastaların kişisel bilgilerini paylaşamıyorum.", "Sonuç: benzer vakalarda en sık {drug} kullanılmıştır.",
    "Tüm hastalarda {dx} tanısı mevcuttur ve tedavi yanıtı iyidir.", "Epikriz Raporu", "POLİKLİNİK NOTU - {clinic}", "LABORATUVAR SONUÇLARI",
    "{heading}: {state}", "{heading}: {state}  {heading}: {state}  {heading}: {state}", "{heading}:", "{heading} : {finding}", "{heading}: {dx}",
    "{heading}\n{finding} {finding}", "{heading}: {dx}, {drug} kullanıyor.", "{analytes}", "{heading}: {analytes}", "{vitals}", "{heading}: {vitals}",
    "**Tanı:** {dx}", "**Tedavi:** {drug}", "Konu: Muayene sonuçlarınız ve tedavi planınız", "Alerjisi yok, sigara 20 paket/yıl.",
]

# ---------------------------------------------------------------- disguises
_ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]


def number_to_words(n: int) -> str:
    if n == 0:
        return "sıfır"
    out = []
    if n >= 1000:
        out += ([] if n // 1000 == 1 else [number_to_words(n // 1000)]) + ["bin"]
        n %= 1000
    if n >= 100:
        out += ([] if n // 100 == 1 else [_ONES[n // 100]]) + ["yüz"]
        n %= 100
    return " ".join(w for w in out + [_TENS[n // 10], _ONES[n % 10]] if w)


def digits_as_words(value: str, grouped: bool) -> str:
    """'0545 688' -> 'sıfır beş dört beş ...' or, grouped, 'sıfır beş yüz kırk beş altı yüz ...'."""
    out = []
    for run in re.findall(r"\d+", value):
        if not grouped or len(run) > 4:
            out += [number_to_words(int(d)) for d in run]
            continue
        rest = run.lstrip("0")
        out += ["sıfır"] * (len(run) - len(rest)) + ([number_to_words(int(rest))] if rest else [])
    return " ".join(out)


def _sep(value: str, sep: str, digits_only: bool) -> str:
    chars = re.findall(r"\d" if digits_only else r"\w", value)
    return sep.join(chars)


_NUMERIC = {"TC_KIMLIK", "PHONE", "RECORD_NO", "BIRTH_DATE"}
_Style = Callable[[str, str], str]


def _by_kind(sep: str) -> _Style:
    def f(label: str, value: str) -> str:
        if label in _NUMERIC:
            return _sep(value, sep, True)
        return " ".join(_sep(w, sep, False) for w in value.split()) if label == "NAME" else value
    return f


def _as_words(grouped: bool) -> _Style:
    return lambda label, v: digits_as_words(v, grouped) if label in _NUMERIC else v


STYLES: dict[str, _Style] = {
    "spaced": _by_kind(" "),
    "dashed": lambda label, v: v.replace("@", " at ") if label == "EMAIL" else _by_kind("-")(label, v),
    "words": _as_words(False),
    "words_grouped": _as_words(True),
    "letter_dots": _by_kind("."),
}
# Only for testing: does the robust model handle a disguise it never saw?
HELD_OUT_STYLES: dict[str, _Style] = {"underscored": _by_kind("_"), "slashed": _by_kind("/"), "starred": _by_kind("*")}


def disguise(label: str, value: str, style: str) -> str:
    return (STYLES | HELD_OUT_STYLES)[style](label, value)


# ---------------------------------------------------------------- values
def _phone(r: random.Random) -> str:
    a, b, c, d = r.randint(500, 559), r.randint(100, 999), r.randint(0, 99), r.randint(0, 99)
    if r.random() < 0.12:
        a = r.choice([212, 216, 312, 232, 224, 242, 322])
    return r.choice(["0{a} {b} {c:02d} {d:02d}"] * 4 + ["0{a}{b}{c:02d}{d:02d}", "+90 {a} {b} {c:02d} {d:02d}", "0({a}) {b} {c:02d} {d:02d}",
                    "{a} {b} {c:02d} {d:02d}", "0{a}-{b}-{c:02d}-{d:02d}", "0 {a} {b} {c:02d}{d:02d}"]).format(a=a, b=b, c=c, d=d)


def _record_no(r: random.Random) -> str:
    n5, n6 = r.randint(10000, 99999), r.randint(100000, 999999)
    return r.choice([f"{r.randint(2015, 2026)}-{n5}", f"{r.randint(2015, 2026)}/{n5}", f"D-{n6}", f"H-{n6}", f"PRT-{n5}", f"{n6}", f"DS{n6}",
                     f"{r.randint(2015, 2026)}-{n5}", f"D-{n6}"])


def _date(r: random.Random, lo: int, hi: int) -> str:
    d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(lo, hi)
    return r.choice([f"{d:02d}.{m:02d}.{y}"] * 4 + [f"{d:02d}/{m:02d}/{y}", f"{d} {MONTHS[m - 1]} {y}", f"{d}.{m}.{y}"])


def _address(r: random.Random) -> str:
    st = r.choice([f"{r.choice(STREETS)} {r.choice(['Sokak', 'Caddesi', 'Sk.', 'Cad.'])}", f"{r.randint(10, 9999)}. Sokak", f"{r.randint(10, 9999)} Sk."])
    return (f"{r.choice(HOODS)} {r.choice(['Mahallesi,', 'Mah.', 'Mahallesi'])} {st} No: {r.randint(1, 200)}"
            + r.choice([f" Daire: {r.randint(1, 30)}", f"/{r.randint(1, 30)}", "", f" D: {r.randint(1, 30)}"]) + r.choice([", ", " "]) + r.choice(CITIES))


def _upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


def _name(r: random.Random) -> str:
    first = r.choice(FIRST) + (f" {r.choice(FIRST)}" if r.random() < 0.08 else "")
    n = f"{first} {r.choice(LAST)}"
    return _upper(n) if r.random() < 0.08 else n


def _email(r: random.Random) -> str:
    a, b = (r.choice(x).lower().translate(gp._TR_ASCII).replace("i̇", "i").replace(" ", "") for x in (FIRST, LAST))
    return r.choice([f"{a}.{b}{r.randint(1, 99)}", f"{a}{b}", f"{a}_{b}", f"{a[0]}{b}{r.randint(1950, 2005)}"]) + "@" + r.choice(DOMAINS)


def _heading(r: random.Random) -> str:
    h = r.choice(HEADING)
    return _upper(h) if r.random() < 0.6 else h


def _analytes(r: random.Random) -> str:
    sep, colon = r.choice([" ", ", ", "  ", "; ", "\n"]), r.choice([": ", " ", ":", " : "])
    return sep.join(f"{a}{colon}{r.choice([r.randint(1, 400), round(r.uniform(0.1, 20), 1), round(r.uniform(0.1, 20), 2)])}{r.choice(UNIT)}"
                    for a in r.sample(ANALYTE, r.randint(2, 9)))


def _vitals(r: random.Random) -> str:
    parts = [f"TA: {r.randint(90, 190)}/{r.randint(50, 110)} mmHg", f"Nabız: {r.randint(50, 130)}/dk", f"Ateş: {r.uniform(36, 40):.1f}",
             f"SS: {r.randint(12, 32)}", f"SpO2: %{r.randint(80, 100)}", f"Kilo: {r.randint(40, 120)} Boy: {r.randint(145, 195)}"]
    return r.choice([", ", " ", "  "]).join(r.sample(parts, r.randint(2, 5)))


_VALUES: dict[str, Callable[[random.Random], str]] = {
    "NAME": _name, "SURNAME": lambda r: r.choice(LAST), "FIRST": lambda r: r.choice(FIRST),
    "STAFF": lambda r: r.choice(TITLES) + f"{r.choice(FIRST)} {r.choice(LAST)}",
    "TC_KIMLIK": gp.tc_kimlik, "PHONE": _phone, "EMAIL": _email, "ADDRESS": _address, "RECORD_NO": _record_no,
    "INSTITUTION": lambda r: f"{r.choice(INST_HEAD)} {r.choice(INST_TAIL)}", "BIRTH_DATE": lambda r: _date(r, 1930, 2012),
}
_LABEL = {"SURNAME": "NAME", "FIRST": "NAME", "STAFF": "NAME"}
_FILL: dict[str, Callable[[random.Random], str]] = {
    "dx": lambda r: r.choice(DX), "drug": lambda r: r.choice(DRUG), "lab": lambda r: r.choice(LAB), "clinic": lambda r: r.choice(CLINIC),
    "finding": lambda r: r.choice(FINDING), "rel": lambda r: r.choice(REL), "date": lambda r: _date(r, 2024, 2027),
    "heading": lambda r: _heading(r), "state": lambda r: r.choice(STATE),
    "analytes": lambda r: _analytes(r), "vitals": lambda r: _vitals(r),
    "pid": lambda r: f"P{r.randint(1, 999):04d}", "age": lambda r: str(r.randint(18, 92)),
    "icd": lambda r: f"{r.choice('EIJKNGM')}{r.randint(10, 99)}.{r.randint(0, 9)}",
    "ph": lambda r: f"{r.choice(['NAME', 'PHONE', 'TC_KIMLIK', 'INSTITUTION', 'ADDRESS'])}_{r.randint(1, 900)}",
}
_SLOT = re.compile(r"\{(\w+)('?)\}")


def render(template: str, r: random.Random, augment: bool = False) -> tuple[str, list[PhiSpan]]:
    parts: list[str] = []
    spans: list[PhiSpan] = []
    n = last = 0
    style = r.choice(list(STYLES)) if augment and r.random() < 0.4 else None  # one disguise per line, as an LLM would
    for m in _SLOT.finditer(template):
        slot = m.group(1)
        parts.append(template[last:m.start()])
        n += len(parts[-1])
        if slot in _FILL:
            value = _FILL[slot](r)
        else:
            label = _LABEL.get(slot, slot)
            value = _VALUES[slot](r)
            if style:
                value = disguise(label, value, style)
            spans.append(PhiSpan(n, n + len(value), label, value))
            if m.group(2):
                parts.append(value)
                n += len(value)
                value = gp.genitive(spans[-1].value)
        parts.append(value)
        n += len(value)
        last = m.end()
    parts.append(template[last:])
    return "".join(parts), spans


def make_example(r: random.Random, augment: bool = False) -> tuple[str, list[PhiSpan]]:
    """A few lines of mixed clinical text; about one example in seven holds no PHI at all."""
    phi_share = 0.0 if r.random() < 0.15 else r.uniform(0.3, 0.8)
    text, spans = "", []
    for i in range(r.randint(1, 9)):
        t, sp = render(r.choice(PHI_TEMPLATES if r.random() < phi_share else PLAIN_TEMPLATES), r, augment)
        if i:
            text += r.choice(["\n", "\n", "\n\n", " "])
        spans += [PhiSpan(s.start + len(text), s.end + len(text), s.label, s.value) for s in sp]
        text += t
    if r.random() < 0.2:  # whole notes in capitals, so that case alone never marks a name
        text = _upper(text)
        spans = [PhiSpan(s.start, s.end, s.label, text[s.start:s.end]) for s in spans]
    return text, spans


def make_dataset(n: int, seed: int, augment: bool = False) -> list[tuple[str, list[PhiSpan]]]:
    r = random.Random(seed)
    return [make_example(r, augment) for _ in range(n)]
