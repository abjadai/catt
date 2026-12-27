import os
import sys
import unicodedata
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("kaldialign")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ed_pl
import eo_pl
from tashkeel_tokenizer import TashkeelTokenizer

MODELS_DIR = Path(os.environ.get("CATT_MODELS_DIR", str(ROOT / "models")))
TEXTS = ["", "كتِب!", "999", "قل ٱكتَب، 12 ab كتب", "شكراً"]


def _same(a, b):
    return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)


class _FakeDecoder(torch.nn.Module):
    """Always prefers damma, then shadda with kasra."""

    def __init__(self, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.inputs = []

    def forward(self, x, *args):
        self.inputs.append(x)
        logits = torch.zeros(x.shape[0], x.shape[1], len(self.tokenizer.tashkeel_list))
        logits[..., self.tokenizer.tashkeel_map["u"]] = 2
        logits[..., self.tokenizer.tashkeel_map["<SK>"]] = 1
        logits[..., self.tokenizer.tashkeel_map["F"]] = 0.5
        return logits


def _fake_model(module):
    tokenizer = TashkeelTokenizer()
    model = module.TashkeelModel(tokenizer, max_seq_len=64, n_layers=1, learnable_pos_emb=False)
    model.transformer.decoder = _FakeDecoder(tokenizer)
    return model


@pytest.mark.parametrize("module", [eo_pl, ed_pl])
def test_option_keeps_user_tashkeel_and_stays_aligned(module):
    model = _fake_model(module)
    expected = ["", "كُتِبُ", "", "قُلُ اُكُتَبُ كُتُبُ", "شُكُرًا"]
    for batch_size in (1, 2, 16):
        assert model.do_tashkeel_batch(TEXTS, batch_size, False, preserve_existing_tashkeel=True) == expected
    assert model.do_tashkeel("كتِب", preserve_existing_tashkeel=True) == "كُتِبُ"
    assert model.do_tashkeel("كتِب") == "كُتُبُ"


def test_encoder_decoder_reads_the_user_tashkeel_while_predicting():
    model = _fake_model(ed_pl)
    model.do_tashkeel_batch(["كتِب"], verbose=False, preserve_existing_tashkeel=True)
    seen = [model.tokenizer.tashkeel_list[i] for i in model.transformer.decoder.inputs[-1][0]]
    assert seen == ["<BOS>", "u", "i", "u"]
    assert _same(model.do_tashkeel("كتّب", preserve_existing_tashkeel=True), "كُتِّبُ")


@pytest.mark.parametrize(
    "module, checkpoint, n_layers, expected",
    [
        (eo_pl, "best_eo_mlm_ns_epoch_193.pt", 6, "كُتِبُ الدَّرْسِ"),
        (ed_pl, "best_ed_mlm_ns_epoch_178.pt", 3, "كُتِبَ الدَّرْسُ"),
    ],
)
def test_real_checkpoints(module, checkpoint, n_layers, expected):
    path = MODELS_DIR / checkpoint
    if not path.exists():
        pytest.skip(f"{checkpoint} not found")
    model = module.TashkeelModel(TashkeelTokenizer(), max_seq_len=1024, n_layers=n_layers, learnable_pos_emb=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    assert _same(model.do_tashkeel("كُتِب الدرس", preserve_existing_tashkeel=True), expected)
    assert _same(model.do_tashkeel("جميل جداً", preserve_existing_tashkeel=True).split()[1], "جِدًّا")
