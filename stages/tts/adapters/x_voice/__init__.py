"""X-Voice(Stage 2)。手本の書き起こしを使わずに、声質だけを複製する。

公式の手順にある prepare_ipa.sh(システムの espeak-ng を入れ替える)は実行しない。
日本語の読みは pyopenjtalk で決まり、espeak-ng を使わないため。
"""

from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from dub_core.stage_api import StageContext
from huggingface_hub import hf_hub_download
from hydra.utils import get_class
from omegaconf import OmegaConf

from x_voice.infer import utils_infer as xv

from .._common import COMMON_DEFAULTS, Job, TtsAdapter

MODEL = "XVoice_Base_Stage2"


class AdapterImpl(TtsAdapter):
    DEFAULTS = {
        **COMMON_DEFAULTS,
        "model": "XRXRX/X-Voice",
        "nfe_step": 16,
        "cfg_strength": 3.0,
        "cfg_strength2": 4.0,
        "speed": 1.0,
        "denoise_ref": True,
    }

    def load(self, ctx: StageContext) -> str:
        repo = self.p["model"]
        cfg = OmegaConf.load(str(files("x_voice").joinpath(f"configs/{MODEL}.yaml"))).model
        self.tokenizer = cfg.tokenizer
        self.vocoder = xv.load_vocoder("vocos", is_local=False, device="cuda")
        self.model = xv.load_model_sft(
            get_class(f"x_voice.model.{cfg.backbone}"),
            OmegaConf.to_container(cfg.arch, resolve=True),
            hf_hub_download(repo, f"{MODEL}/model_70000.safetensors"),
            mel_spec_type="vocos",
            vocab_file=str(files("x_voice").joinpath("infer/examples/vocab.txt")),
            device="cuda",
            tokenizer=self.tokenizer,
            mel_spec_kwargs=OmegaConf.to_container(cfg.mel_spec, resolve=True),
        )
        self.srp = xv.load_srp_model(
            str(files("rate_pred").joinpath("configs/SpeedPredict_Multilingual.yaml")),
            hf_hub_download(repo, "SpeedPredictor/model_28000.safetensors"),
            "cuda",
        )
        self.ipa = xv.get_ipa_tokenizer_cache(self.tokenizer, bool(cfg.get("stress", True)))
        self.refs: dict[Path, str] = {}
        return repo

    def synthesize(self, job: Job, ref_wav: Path, seed: int) -> tuple[np.ndarray, int]:
        if ref_wav not in self.refs:
            self.refs[ref_wav], _ = xv.preprocess_ref_audio_text(str(ref_wav), "unused.")
        torch.manual_seed(seed)
        x, sr, _ = xv.infer_xvoice_droptext_process(
            self.refs[ref_wav],
            [job.text],
            [[("ja", job.text)]],
            self.tokenizer,
            self.ipa,
            self.model,
            self.vocoder,
            getattr(self.model.transformer, "lang_to_id", {}),
            self.srp,
            mel_spec_type_value="vocos",
            nfe_step_value=self.p["nfe_step"],
            cfg_strength_value=self.p["cfg_strength"],
            layered=True,
            cfg_strength2_value=self.p["cfg_strength2"],
            local_speed=self.p["speed"],
            denoise_ref=self.p["denoise_ref"],
            loudness_norm=True,
            post_processing=True,
            device_name="cuda",
        )
        x = x[0] if isinstance(x, list) else x
        return np.asarray(x, dtype=np.float32).reshape(-1), sr
