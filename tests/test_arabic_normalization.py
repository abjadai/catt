import os
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

import bw2ar
import utils
from catt_models_onnx import CATTEncoderDecoder, CATTEncoderOnly
from tashkeel_tokenizer_onnx import TashkeelTokenizer


def test_alef_wasla_normalized_not_deleted():
    raw = "بِٱسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ"
    cleaned = utils.remove_non_arabic(raw)
    assert cleaned == "باسم الله الرحمن الرحيم"

    raw_uthmani = "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ"
    assert utils.remove_non_arabic(raw_uthmani) == "بسم الله الرحمن الرحيم"

    tok = TashkeelTokenizer()
    assert tok.remove_tashkeel("ٱلْعِلْمُ نُورٌ") == "العلم نور"


def test_dagger_alif_not_split_into_spaces():
    assert utils.remove_non_arabic("هَٰذَا كِتَابُ ٱلرَّحْمَٰنِ") == "هذا كتاب الرحمن"


def test_lam_alef_presentation_ligatures_normalized():
    raw = "\ufefb \ufefc \ufef7 \ufef8 \ufef9 \ufefa \ufef5 \ufef6"
    assert utils.remove_non_arabic(raw) == "لا لا لأ لأ لإ لإ لآ لآ"
    tok = TashkeelTokenizer()
    ids, _ = tok.encode("ا\ufef9س\ufefcم", test_match=False)
    assert len(ids) > 4


def test_hamza_and_madda_stored_as_separate_characters_are_kept():
    text = "سأل أحمد المؤمن إلى القرآن شيئا"
    decomposed = unicodedata.normalize("NFD", text)
    assert decomposed != text
    assert utils.remove_non_arabic(decomposed) == text
    assert TashkeelTokenizer().clean_text(decomposed) == text

    # a vowel may come between the letter and its hamza
    assert utils.remove_non_arabic("ا\u064e\u0654حمد") == "أحمد"
    merged = utils.merge_user_tashkeel(unicodedata.normalize("NFD", "سُأل"), "سَأَلَ")
    assert merged == "سُأَلَ"


def test_bw2ar_cli_missing_arg_no_index_error():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "bw2ar.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Usage:" in proc.stderr
    assert "IndexError" not in proc.stderr


def test_merge_user_tashkeel_preserves_explicit_words():
    raw = "هذا نُمُوذَجٌ جديد"
    pred = "هَذَا نَمُوذَجٌ جَدِيدٌ"
    merged = utils.merge_user_tashkeel(raw, pred)
    assert merged == "هَذَا نُمُوذَجٌ جَدِيدٌ"


def _same(a, b):
    """Compare texts regardless of the order in which shadda and the vowel were typed."""
    return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)


def test_merge_fills_in_letters_the_user_left_unmarked():
    cases = [
        # user text, prediction, expected
        ("ذهب محمّد", "ذَهَبَ مُحَمَّدٌ", "ذَهَبَ مُحَمَّدٌ"),  # shadda only
        ("كُتب الدرس", "كَتَبَ الدَّرْسَ", "كُتَبَ الدَّرْسَ"),  # one vowel overrides the prediction
        ("قرأ الطالبُ", "قَرَأَ الطَّالِبِ", "قَرَأَ الطَّالِبُ"),  # case ending only
        ("هٰذا", "هَذَا", "هَٰذَا"),  # dagger alif only
        ("درّس", "دَرْسٌ", "دَرّسٌ"),  # shadda never combined with sukun
        ("الجُودة", "الْجَوْدَةِ", "الْجُودَةِ"),  # waw lengthens the user's damma
    ]
    for raw, pred, expected in cases:
        assert _same(utils.merge_user_tashkeel(raw, pred), expected)


def test_merge_never_writes_tanwin_twice():
    assert utils.merge_user_tashkeel("شكراً", "شُكْرًا") == "شُكْرًا"
    assert utils.merge_user_tashkeel("شكرًا", "شُكْرَاً") == "شُكْرًا"
    assert utils.merge_user_tashkeel("شكراً", "شُكْرَاً") == "شُكْرَاً"
    assert utils.merge_user_tashkeel("معاً", "مَعَا") == "مَعًا"
    assert utils.merge_user_tashkeel("هدىً", "هُدًى") == "هُدًى"


def test_tanwin_on_the_alef_keeps_the_predicted_shadda():
    assert _same(utils.merge_user_tashkeel("جداً", "جِدًّا"), "جِدًّا")
    assert _same(utils.merge_user_tashkeel("حقّاً", "حَقًا"), "حَقًّا")


def test_predicted_shadda_is_kept_with_a_user_dagger_alif():
    assert _same(utils.merge_user_tashkeel("اللٰه", "اللَّهُ"), "اللَّٰهُ")


class _FakeEncoderDecoder(CATTEncoderDecoder):
    """Encoder-decoder without model files. Always prefers damma, then shadda with kasra."""

    def __init__(self):
        self.tokenizer = TashkeelTokenizer()
        self.auto_preprocess = True
        self.src_pad_idx = self.tokenizer.letters_map["<PAD>"]
        self.trg_pad_idx = self.tokenizer.tashkeel_map["<PAD>"]
        self.decoder_inputs = []

    def _run_encoder(self, src):
        return src

    def _run_decoder(self, trg, enc_src, src):
        self.decoder_inputs.append(trg.copy())
        logits = np.zeros(trg.shape + (len(self.tokenizer.tashkeel_list),))
        logits[..., self.tokenizer.tashkeel_map["u"]] = 2
        logits[..., self.tokenizer.tashkeel_map["<SK>"]] = 1
        logits[..., self.tokenizer.tashkeel_map["F"]] = 0.5
        return logits


def test_injection_feeds_user_tashkeel_to_the_decoder():
    model = _FakeEncoderDecoder()
    out = model.do_tashkeel("كتِب", preserve_existing_tashkeel=True)
    assert out == "كُتِبُ"
    seen = [model.tokenizer.tashkeel_list[i] for i in model.decoder_inputs[-1][0]]
    assert seen == ["<BOS>", "u", "i", "u"]  # the decoder saw the user's kasra, not its own damma

    model.decoder_inputs.clear()
    assert model.do_tashkeel("كتِب") == "كُتُبُ"
    seen = [model.tokenizer.tashkeel_list[i] for i in model.decoder_inputs[-1][0]]
    assert seen == ["<BOS>", "u", "u", "u"]  # option off: nothing is injected


def test_injection_lets_the_model_choose_the_vowel_of_a_bare_shadda():
    model = _FakeEncoderDecoder()
    assert _same(model.do_tashkeel("كتّب", preserve_existing_tashkeel=True), "كُتِّبُ")


def test_injection_stays_aligned_across_a_batch():
    model = _FakeEncoderDecoder()
    texts = ["", "كتِب!", "999", "قل ٱكتَب، 12 ab كتب", "شكراً"]
    expected = ["", "كُتِبُ", "", "قُلُ اُكُتَبُ كُتُبُ", "شُكُرًا"]
    for batch_size in (1, 2, 16):
        out = model.do_tashkeel_batch(texts, batch_size, verbose=False, preserve_existing_tashkeel=True)
        assert out == expected


ED_DIR = Path(os.environ.get("CATT_ED_MODEL_DIR", str(ROOT / "onnx_models" / "ed_model")))


@pytest.mark.skipif(
    not ((ED_DIR / "encoder.onnx").exists() and (ED_DIR / "decoder.onnx").exists()),
    reason="encoder-decoder ONNX files not found",
)
def test_injection_changes_the_letters_after_the_mark():
    model = CATTEncoderDecoder(str(ED_DIR / "encoder.onnx"), str(ED_DIR / "decoder.onnx"))
    assert _same(model.do_tashkeel("كُتِب الدرس", preserve_existing_tashkeel=True), "كُتِبَ الدَّرْسُ")
    assert _same(model.do_tashkeel("قُتل الرجل", preserve_existing_tashkeel=True), "قُتِلَ الرَّجُلُ")
    assert _same(model.do_tashkeel("جميل جداً", preserve_existing_tashkeel=True).split()[1], "جِدًّا")


EO_DIR = Path(os.environ.get("CATT_EO_MODEL_DIR", str(ROOT / "onnx_models" / "eo_model")))


@pytest.mark.skipif(
    not ((EO_DIR / "encoder.onnx").exists() and (EO_DIR / "decoder.onnx").exists()),
    reason="encoder-only ONNX files not found",
)
def test_onnx_empty_and_partial_tashkeel():
    model = CATTEncoderOnly(encoder_path=str(EO_DIR / "encoder.onnx"), decoder_path=str(EO_DIR / "decoder.onnx"))
    assert model.do_tashkeel("12345 !!!") == ""
    assert model.do_tashkeel_batch(["", "العلم نور", "999"], verbose=False)[0] == ""
    out_preserved = model.do_tashkeel(
        "هذا نُمُوذَجٌ صغير.", preserve_existing_tashkeel=True
    )
    assert "نُمُوذَجٌ" in out_preserved
    out_wasla = model.do_tashkeel("بِٱسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ")
    assert len(out_wasla.split()) == 4
    out_partial = model.do_tashkeel("ذهب محمّد إلى المدرسة", preserve_existing_tashkeel=True)
    assert _same(out_partial.split()[1], "مُحَمَّدٌ")

    model.auto_preprocess = False
    assert model.do_tashkeel_batch(["!!!", "\u064e", "العلم نور"], verbose=False)[:2] == ["", ""]
