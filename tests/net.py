"""Small random networks in the layout of the real ones, saved where the server looks for them."""

import json

import torch

from lipreading_mcp.readers import panel
from lipreading_mcp.readers.net import VSR, LanguageModel

SMALL = {"dim": 16, "heads": 2, "hidden": 16, "layers": 1, "dec_hidden": 16, "dec_layers": 1, "legacy": False}


def save(names):
    """The first pair are Conformers with 5049 word pieces, the second Transformers with 1049."""
    torch.manual_seed(3)
    for name in panel.parts(names):
        about = panel.CHECKPOINTS[name]
        vocab = about.vocabulary + 49
        conf = [vocab, vocab, {"transformer_encoder_attn_layer_type": "rel_mha", "rel_pos_type": "latest"}]
        if name.startswith("lm"):
            model = LanguageModel(vocab, 8, dim=16, heads=2, hidden=16, layers=1, positions=False)
            conf = [vocab, vocab, {"head": 2, "pos_enc": "none"}]
        else:
            model = VSR(vocab=vocab, kernel=31 if about.vocabulary == 5000 else 0, **SMALL)
        folder = panel.folder(name)
        folder.mkdir(parents=True)
        torch.save(model.state_dict(), folder / "model.pth")
        (folder / "model.json").write_text(json.dumps(conf))
