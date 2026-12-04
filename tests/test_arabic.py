import json
import pytest
from shamy_arabic import (normalize, strip_diacritics, to_ascii_digits, squeeze_repeats,
                          arabizi_to_arabic, is_arabizi, DialectClassifier, predict_dialect, DIALECTS)
from shamy_arabic._corpus import TRAIN, TEST


def test_strip_diacritics():
    assert strip_diacritics("مُحَمَّدٌ") == "محمد"
    assert strip_diacritics("كـــتاب") == "كتاب"

def test_digits_and_repeats():
    assert to_ascii_digits("٢٠٢٤ و۱۲") == "2024 و12"
    assert squeeze_repeats("جداااا", 1) == "جدا"
    assert squeeze_repeats("هههه", 2) == "هه"

def test_normalize_arabic_number_separators():
    assert normalize("٣٫١٤ و ١٬٢٣٤") == "3.14 و 1,234"
    assert normalize("٣٫١٤", digits=False) == "٣٫١٤"
    assert to_ascii_digits("٣٫١٤") == "3٫14"

def test_normalize_defaults():
    assert normalize("أَحْمَد  إبراهيم آمن؟") == "احمد ابراهيم امن?"
    assert normalize("مصرررر ٣") == "مصر 3"
    assert normalize("على", ya=True) == "علي"
    assert normalize("مدرسة", ta_marbuta=True) == "مدرسه"
    assert normalize("مدرسة") == "مدرسة"

@pytest.mark.parametrize("src,expected", [
    ("کتاب", "كتاب"),
    ("علی", "علي"),
    ("ھذا", "هذا"),
    ("پگچڤ", "پگچڤ"),
    ("كتاب علي هذا", "كتاب علي هذا"),
])
def test_normalize_persian_urdu_lookalikes(src, expected):
    assert normalize(src) == expected

@pytest.mark.parametrize("options,src,expected", [
    ({"alef": False}, "أحمد", "أحمد"),
    ({"digits": False}, "٣", "٣"),
    ({"punct": False}, "متى؟", "متى؟"),
    ({"repeats": 0}, "جدااااا", "جدااااا"),
    ({"diacritics": False}, "كِــتاب", "كِتاب"),
])
def test_normalize_disabled_steps(options, src, expected):
    assert normalize(src, **options) == expected

@pytest.mark.parametrize("src,exp", [
    ("ana", "انا"),
    ("ezayak ya habibi", "ازيك يا حبيبي"),
    ("3arabi", "عربي"),
    ("7abibi", "حبيبي"),
    ("shukran", "شكرا"),
    ("sa7 w mesh kteer", "صح و مش كتير"),
    ("ma3lesh", "معلش"),
    ("el kitab", "ال كتاب"),
    ("elkitab", "الكتاب"),
    ("2ahwa", "قهوة"),
    ("mohamed 2024", "محمد 2024"),
    ("7ob", "حب"),
    ("el7ob", "الحب"),
    ("mo7tram", "محترم"),
    ("kebdet", "كبدة"),
    ("el7amdolellah", "الحمدلله"),
    ("3a4an", "عشان"),
    ("2a7mar", "أحمر"),
    ("fo2", "فوق"),
])
def test_arabizi_cases(src, exp):
    assert arabizi_to_arabic(src) == exp

def test_arabizi_digits_letters_and_digraphs():
    out = arabizi_to_arabic("sh5s")
    assert out.startswith("ش") and "خ" in out
    assert "غ" in arabizi_to_arabic("8ali") and "ق" in arabizi_to_arabic("9alb")
    assert "ط" in arabizi_to_arabic("6ayyib")

@pytest.mark.parametrize("src,exp", [
    ("ana 3ayez a2ol 7aga", "انا عايز اقول حاجة"),
    ("3ayez 7aga", "عايز حاجة"),
    ("a2olak", "اقولك"),
    ("howa 3ayez y2ol 7aga", "هو عايز يقول حاجة"),
    ("e7na 3ayezin n2ol 7aga", "احنا عايزين نقول حاجة"),
    ("ana raye7 el madrasa", "انا رايح ال مدرسة"),
    ("madrasa", "مدرسة"),
    ("el7aga", "الحاجة"),
    ("hona", "هنا"),
    ("3ashan keda", "عشان كده"),
    ("2alb", "قلب"),
])
def test_arabizi_egyptian_words(src, exp):
    """Regression tests for the words the letter rules used to mangle:
    2 as qaf, word-final -a as ta marbuta, and common Egyptian lexicon entries."""
    assert arabizi_to_arabic(src) == exp


def test_arabizi_keeps_punctuation_and_arabic():
    assert arabizi_to_arabic("ahlan, ezayak?") == "اهلا، ازيك؟"
    assert arabizi_to_arabic("مرحبا") == "مرحبا"

def test_is_arabizi():
    assert is_arabizi("ana 3ayez a2ol 7aga")
    assert is_arabizi("ana 7abibi")
    assert is_arabizi("salam 3alaykom")
    assert is_arabizi("ezayak ya habibi")
    assert not is_arabizi("I love 3D movies")
    assert not is_arabizi("H2O is water")
    assert not is_arabizi("Hello how are you doing today")
    assert not is_arabizi("مرحبا")
    assert not is_arabizi("")

def test_classifier_heldout_accuracy():
    clf = DialectClassifier().fit(TRAIN)
    acc = clf.accuracy(TEST)
    print("held-out accuracy", acc)
    assert acc >= 0.8


def test_classifier_accuracy_handles_empty_data():
    clf = DialectClassifier().fit(TRAIN)
    assert clf.accuracy({}) == 0.0
    assert clf.accuracy([]) == 0.0
    assert clf.accuracy([("ازيك يا باشا", "EGY")]) == 1.0

def test_classifier_known_sentences():
    assert predict_dialect("ازيك يا باشا عامل ايه النهاردة") == "EGY"
    assert predict_dialect("شو بدك تعمل هلق") == "LEV"
    assert predict_dialect("ابغى اروح الحين وش تبي") == "GLF"
    assert predict_dialect("واش نتا غادي تجي دابا بزاف") == "MAG"
    assert predict_dialect("يجب علينا أن نحافظ على البيئة") == "MSA"

@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_predict_dialect_blank_returns_none(text):
    assert predict_dialect(text) is None


@pytest.mark.parametrize("text", ["12345", "hello world", "؟؟؟", "...", "،؛", "123 abc !!"])
def test_predict_dialect_without_arabic_letters_returns_none(text):
    assert predict_dialect(text) is None

def test_proba_and_save_load(tmp_path):
    clf = DialectClassifier().fit(TRAIN)
    p = clf.predict_proba("انا مش عارف ايه ده")
    assert abs(sum(p.values()) - 1) < 1e-9 and set(p) == set(DIALECTS)
    f = tmp_path / "m.json"; clf.save(f)
    clf2 = DialectClassifier.load(f)
    assert clf2.predict("ايه الحلاوة دي") == clf.predict("ايه الحلاوة دي")

def test_pipeline_arabizi_then_dialect():
    assert predict_dialect(arabizi_to_arabic("ezayak ya basha eh el a5bar")) == "EGY"


@pytest.mark.parametrize("src,exp", [
    ("kter", "كتير"),
    ("awiy", "اوي"),
    ("gdn", "جدا"),
    ("masa", "مساء"),
    ("masaa", "مساء"),
    ("masa el5eer", "مساء الخير"),
])
def test_arabizi_variants_kept(src, exp):
    """Spellings that must keep working alongside each other.

    awiy and masaa were added by a contributor; kter, gdn and masa were
    accidentally dropped in the same change and are restored here, so the
    greeting "masa el5eer" converts to مساء الخير again.
    """
    assert arabizi_to_arabic(src) == exp


def test_estethmar_word():
    """Word contributed in PR #16."""
    assert arabizi_to_arabic("estethmar") == "استثمار"


def test_names_saad_soad():
    from shamy_arabic import arabizi_to_arabic
    assert arabizi_to_arabic("saad") == "سعد"
    assert arabizi_to_arabic("Saad") == "سعد"
    assert arabizi_to_arabic("soad") == "سعاد"


def test_ta5asous():
    from shamy_arabic import arabizi_to_arabic
    assert arabizi_to_arabic("ta5asous") == "تخصص"


@pytest.mark.parametrize("word,expected", [
    ("elephant", "البهنت"),   # "ph" is not Arabizi: the el- is part of the word, not the article
    ("alien", "الين"),        # "ie" is not an Arabizi vowel pair
    ("election", "الكتيون"),  # "io" is not an Arabizi vowel pair
    ("eloua", "الوة"),        # "ua" follows the allowed "ou" and overlaps with it
])
def test_el_al_prefix_not_taken_for_english_spellings(word, expected):
    assert arabizi_to_arabic(word) == expected
    # the old behaviour split off the article and converted the rest on its own
    assert arabizi_to_arabic(word) != "ال" + arabizi_to_arabic(word[2:])


@pytest.mark.parametrize("word,expected", [("el3eb", "العب"), ("elkheir", "الخير")])
def test_el_prefix_kept_for_arabizi_words(word, expected):
    assert arabizi_to_arabic(word) == expected
    assert arabizi_to_arabic(word.replace("el", "al", 1)) == expected


@pytest.mark.parametrize("keep", [0, -1])
def test_squeeze_repeats_rejects_keep_below_one(keep):
    with pytest.raises(ValueError):
        squeeze_repeats("aaab", keep)


def test_normalize_repeats_zero_leaves_repeats_alone():
    assert normalize("مصرررر", repeats=0) == "مصرررر"
    assert squeeze_repeats("aaab", 1) == "ab"


def test_version_matches_pyproject():
    import pathlib
    import re
    import shamy_arabic

    pyproject = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None
    assert shamy_arabic.__version__ == match.group(1)


@pytest.mark.parametrize("src,expected", [
    ("1000", "1000"),
    ("2000000", "2000000"),
    ("٢٠٠٠٠٠٠", "2000000"),
    ("999", "999"),
    ("جداااا", "جدا"),
    ("سعر 1000 جنيهههه", "سعر 1000 جنيه"),
])
def test_normalize_keeps_digit_runs(src, expected):
    assert normalize(src) == expected


def test_squeeze_repeats_leaves_digit_runs():
    assert squeeze_repeats("aaa1000", 1) == "a1000"
    assert squeeze_repeats("1000", 2) == "1000"


def test_arabizi_leaves_mentions_and_hashtags():
    assert arabizi_to_arabic("@ahmed7 shof da") == "@ahmed7 شوف ده"
    assert arabizi_to_arabic("#ana_7abibi") == "#ana_7abibi"
    assert arabizi_to_arabic("@user #tag 7abibi") == "@user #tag حبيبي"


@pytest.mark.parametrize("src,expected", [
    ("@ahmed7", "@ahmed7"),
    ("#tag", "#tag"),
    ("mohamed 2024 @mohamed_2024", "محمد 2024 @mohamed_2024"),
])
def test_arabizi_handles_stay_verbatim(src, expected):
    assert arabizi_to_arabic(src) == expected


@pytest.mark.parametrize("src,options,expected", [
    ("10000000", {}, "10000000"),
    ("١٠٠٠٠٠٠٠", {}, "10000000"),
    ("سعر 10000000 جنيه", {}, "سعر 10000000 جنيه"),
    ("جداااا 1000", {}, "جدا 1000"),
    ("3.14", {}, "3.14"),
    ("1,000,000", {}, "1,000,000"),
    ("١٠٠٠٠٠٠٠", {"digits": False}, "١٠٠٠٠٠٠٠"),
    ("٠٠٠٠", {"digits": False}, "٠٠٠٠"),
    ("جداااا 1000", {"repeats": 0}, "جداااا 1000"),
    ("جداااا 1000", {"repeats": 2}, "جداا 1000"),
    ("0000", {"repeats": 0}, "0000"),
    ("0000", {"repeats": 2}, "0000"),
    ("٠٠٠٠", {"digits": False, "repeats": 0}, "٠٠٠٠"),
    ("٠٠٠٠", {"digits": False, "repeats": 2}, "٠٠٠٠"),
    ("3.14 1,000,000", {"repeats": 0}, "3.14 1,000,000"),
    ("3.14 1,000,000", {"repeats": 2}, "3.14 1,000,000"),
])
def test_normalize_preserves_numbers_across_options(src, options, expected):
    assert normalize(src, **options) == expected

@pytest.mark.parametrize("missing_key", ["alpha", "counts", "priors"])
def test_classifier_load_rejects_missing_model_keys(tmp_path, missing_key):
    model = {"alpha": 0.3, "counts": {}, "priors": {}}
    del model[missing_key]
    path = tmp_path / "invalid-model.json"
    path.write_text(json.dumps(model), encoding="utf-8")

    with pytest.raises(ValueError, match=str(path)) as exc_info:
        DialectClassifier.load(path)

    assert "not a valid saved DialectClassifier model" in str(exc_info.value)


@pytest.mark.parametrize("contents", ["", "not valid JSON", "{"])
def test_classifier_load_rejects_invalid_json(tmp_path, contents):
    path = tmp_path / "invalid-model.json"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=str(path)) as exc_info:
        DialectClassifier.load(path)

    assert "not a valid saved DialectClassifier model" in str(exc_info.value)

@pytest.mark.parametrize("src,expected", [
    ("ab3tli email ana@mail.com", "ابعتلي اميل ana@mail.com"),
    ("shof https://example.com/page", "شوف https://example.com/page"),
    ("shof http://example.com:8080/a%20b", "شوف http://example.com:8080/a%20b"),
    ("shof WWW.Example.com/7abibi", "شوف WWW.Example.com/7abibi"),
    ("ana First.Last+tag@sub.example.co.uk", "انا First.Last+tag@sub.example.co.uk"),
    ("ana user_name@my-domain.example, 7abibi?", "انا user_name@my-domain.example، حبيبي؟"),
    ("shof https://example.com/search?q=ana,7abibi&next=a?b#part",
     "شوف https://example.com/search?q=ana,7abibi&next=a?b#part"),
    ("shof https://example.com/?q=a,", "شوف https://example.com/?q=a,"),
    ("shof (https://example.com/page), 7abibi?", "شوف (https://example.com/page)، حبيبي؟"),
    ("shof https://example.com/page?", "شوف https://example.com/page؟"),
    ("ana@mail.com https://example.com/#tag", "ana@mail.com https://example.com/#tag"),
    ("@user #tag 7abibi", "@user #tag حبيبي"),
    ("ahlan, ezayak?", "اهلا، ازيك؟"),
    ("مرحبا,?", "مرحبا,?"),
    ("", ""),
])
def test_arabizi_preserves_links_and_emails(src, expected):
    assert arabizi_to_arabic(src) == expected


def test_normalize_folds_presentation_forms():
    assert normalize("\ufefb") == "\u0644\u0627"
    assert normalize("\ufdf2") == "\u0627\u0644\u0644\u0647"
    assert normalize("\ufee3\ufeae\ufea3\ufe92\ufe8e") == normalize("\u0645\u0631\u062d\u0628\u0627")
    assert normalize("\ufe8d\ufedf\ufeb4\ufefc\ufee1") == "\u0627\u0644\u0633\u0644\u0627\u0645"


@pytest.mark.parametrize("method", ["predict", "predict_proba", "scores"])
def test_unfitted_classifier_raises_not_fitted(method):
    with pytest.raises(ValueError, match="not fitted"):
        getattr(DialectClassifier(), method)("\u0645\u0631\u062d\u0628\u0627")


def test_default_classifier_still_predicts_after_unfitted_check():
    from shamy_arabic import default_classifier
    assert default_classifier().predict("\u0627\u0632\u064a\u0643 \u064a\u0627 \u0628\u0627\u0634\u0627 \u0639\u0627\u0645\u0644 \u0627\u064a\u0647") in DIALECTS
