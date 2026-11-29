import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bw2ar
import utils
from catt_models_onnx import CATTEncoderOnly, _merge_user_tashkeel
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
    merged = _merge_user_tashkeel(raw, pred)
    assert merged == "هَذَا نُمُوذَجٌ جَدِيدٌ"


def test_onnx_empty_and_partial_tashkeel_if_models_present():
    eo_dir = Path(os.environ.get("CATT_EO_MODEL_DIR", str(ROOT / "onnx_models" / "eo_model")))
    enc = eo_dir / "encoder.onnx"
    dec = eo_dir / "decoder.onnx"
    if not (enc.exists() and dec.exists()):
        return
    model = CATTEncoderOnly(encoder_path=str(enc), decoder_path=str(dec))
    assert model.do_tashkeel("12345 !!!") == ""
    assert model.do_tashkeel_batch(["", "العلم نور", "999"], verbose=False)[0] == ""
    out_preserved = model.do_tashkeel(
        "هذا نُمُوذَجٌ صغير.", preserve_existing_tashkeel=True
    )
    assert "نُمُوذَجٌ" in out_preserved
    out_wasla = model.do_tashkeel("بِٱسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ")
    assert len(out_wasla.split()) == 4
