import os
import traceback
import logging

logger = logging.getLogger(__name__)

import numpy as np
import soundfile as sf
import torch
from io import BytesIO

from infer.lib.audio import load_audio, wav2
from infer.lib.infer_pack.models import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)
from infer.modules.vc.pipeline import Pipeline
from infer.modules.vc.utils import *


class VC:
    def __init__(self, config):
        self.n_spk = None
        self.tgt_sr = None
        self.net_g = None
        self.pipeline = None
        self.cpt = None
        self.version = None
        self.if_f0 = None
        self.version = None
        self.hubert_model = None
        self.loaded_model_path = None
        self.loaded_model_name = None
        self.model_loaded = False
        self.last_exception = None
        self.config = config
        self.clear_loaded_model()

    def clear_loaded_model(self, clear_hubert=False):
        """Reset loaded model/pipeline state so downstream calls know nothing is ready."""
        if getattr(self, "net_g", None) is not None:
            try:
                del self.net_g
            except Exception:
                pass
        if getattr(self, "cpt", None) is not None:
            try:
                del self.cpt
            except Exception:
                pass
        self.net_g = None
        self.cpt = None
        self.pipeline = None
        self.n_spk = None
        self.tgt_sr = None
        self.if_f0 = None
        self.version = None
        self.model_loaded = False
        self.loaded_model_path = None
        self.loaded_model_name = None
        self.last_exception = None
        if clear_hubert and getattr(self, "hubert_model", None) is not None:
            try:
                del self.hubert_model
            except Exception:
                pass
            self.hubert_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _record_exception(self, exc):
        self.last_exception = traceback.format_exc()
        logger.error(exc if isinstance(exc, str) else self.last_exception)

    def load_model_by_path(self, model_path):
        """Load checkpoint from an explicit file path."""
        logger.info("Attempting to load model from %s", model_path)
        if not model_path:
            raise FileNotFoundError("No model path provided")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self.clear_loaded_model()
        try:
            self.cpt = torch.load(model_path, map_location="cpu")
            self.tgt_sr = self.cpt["config"][-1]
            self.cpt["config"][-3] = self.cpt["weight"]["emb_g.weight"].shape[0]
            self.if_f0 = self.cpt.get("f0", 1)
            self.version = self.cpt.get("version", "v1")
            synthesizer_class = {
                ("v1", 1): SynthesizerTrnMs256NSFsid,
                ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
                ("v2", 1): SynthesizerTrnMs768NSFsid,
                ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
            }
            selected_class = synthesizer_class.get(
                (self.version, self.if_f0), SynthesizerTrnMs256NSFsid
            )
            self.net_g = selected_class(
                *self.cpt["config"], is_half=self.config.is_half
            )
            del self.net_g.enc_q
            self.net_g.load_state_dict(self.cpt["weight"], strict=False)
            self.net_g.eval().to(self.config.device)
            if self.config.is_half:
                self.net_g = self.net_g.half()
            else:
                self.net_g = self.net_g.float()
            self.pipeline = Pipeline(self.tgt_sr, self.config)
            self.n_spk = self.cpt["config"][-3]
            self.model_loaded = True
            self.loaded_model_path = model_path
            self.loaded_model_name = os.path.basename(model_path)
            self.last_exception = None
            logger.info("Model loaded successfully: %s", self.loaded_model_name)
            return {
                "n_spk": self.n_spk,
                "if_f0": self.if_f0,
                "version": self.version,
            }
        except Exception as exc:  # pylint: disable=broad-except
            self._record_exception(exc)
            self.clear_loaded_model()
            raise

    def get_runtime_state(self):
        """Return a snapshot of current runtime state for diagnostics."""
        rmvpe_ready = (
            hasattr(self.pipeline, "model_rmvpe")
            and getattr(self.pipeline, "model_rmvpe") is not None
            if self.pipeline is not None
            else False
        )
        return {
            "model_loaded": self.model_loaded,
            "model_path": self.loaded_model_path,
            "model_name": self.loaded_model_name,
            "pipeline_ready": self.pipeline is not None,
            "hubert_loaded": self.hubert_model is not None,
            "rmvpe_loaded": rmvpe_ready,
            "last_exception": self.last_exception,
            "tgt_sr": self.tgt_sr,
        }

    def is_ready(self):
        return (
            self.model_loaded and self.pipeline is not None and self.net_g is not None
        )

    def get_vc(self, sid, *to_return_protect):
        logger.info("Get sid: " + sid)

        def _protect_updates():
            defaults = (0.5, 0.33)
            prev0 = to_return_protect[0] if len(to_return_protect) > 0 else defaults[0]
            prev1 = to_return_protect[1] if len(to_return_protect) > 1 else defaults[1]
            visible_flag = self.if_f0 not in (0, None)
            return (
                {
                    "visible": visible_flag,
                    "value": prev0 if visible_flag else defaults[0],
                    "__type__": "update",
                },
                {
                    "visible": visible_flag,
                    "value": prev1 if visible_flag else defaults[1],
                    "__type__": "update",
                },
            )

        if sid == "" or sid == []:
            logger.info("Clearing loaded model via UI reset")
            self.clear_loaded_model()
            protect_updates = _protect_updates()
            return (
                {"visible": False, "__type__": "update"},
                protect_updates[0],
                protect_updates[1],
                "",
                "",
            )
        person = os.path.join(os.getenv("weight_root"), sid)
        try:
            model_info = self.load_model_by_path(person)
        except Exception:
            traceback.print_exc()
            protect_updates = _protect_updates()
            return (
                {"visible": False, "__type__": "update"},
                protect_updates[0],
                protect_updates[1],
                "",
                "",
            )
        protect_updates = _protect_updates()
        index = {"value": get_index_path_from_model(sid), "__type__": "update"}
        logger.info("Select index: " + index["value"])
        n_spk = model_info["n_spk"]

        return (
            (
                {"visible": True, "maximum": n_spk, "__type__": "update"},
                protect_updates[0],
                protect_updates[1],
                index,
                index,
            )
            if to_return_protect
            else {"visible": True, "maximum": n_spk, "__type__": "update"}
        )

    def vc_single(
        self,
        sid,
        input_audio_path,
        f0_up_key,
        f0_file,
        f0_method,
        file_index,
        file_index2,
        index_rate,
        filter_radius,
        resample_sr,
        rms_mix_rate,
        protect,
    ):
        if not self.is_ready():
            message = "Model is not loaded. Please load a model before converting."
            logger.warning(message)
            self.last_exception = message
            return message, (None, None)
        if not input_audio_path:
            message = "You need to provide an input audio file"
            logger.warning(message)
            self.last_exception = message
            return message, (None, None)
        logger.info(
            "Starting inference: model=%s, audio=%s, pitch=%s, shift=%s",
            self.loaded_model_name,
            input_audio_path,
            f0_method,
            f0_up_key,
        )
        logger.info("Pitch extractor method selected: %s", f0_method)
        f0_up_key = int(f0_up_key)
        try:
            logger.info("Loading audio from %s", input_audio_path)
            audio = load_audio(input_audio_path, 16000)
            audio_max = np.abs(audio).max() / 0.95
            if audio_max > 1:
                audio /= audio_max
            times = [0, 0, 0]

            if self.hubert_model is None:
                logger.info("Loading hubert model for inference")
                self.hubert_model = load_hubert(self.config)

            if file_index:
                file_index = (
                    file_index.strip(" ")
                    .strip('"')
                    .strip("\n")
                    .strip('"')
                    .strip(" ")
                    .replace("trained", "added")
                )
            elif file_index2:
                file_index = file_index2
            else:
                file_index = ""  # default to empty when nothing valid is supplied
            if file_index:
                logger.info("Using feature index: %s", file_index)
            else:
                logger.info("Proceeding without feature index")

            logger.info("Invoking pipeline for inference")
            audio_opt = self.pipeline.pipeline(
                self.hubert_model,
                self.net_g,
                sid,
                audio,
                input_audio_path,
                times,
                f0_up_key,
                f0_method,
                file_index,
                index_rate,
                self.if_f0,
                filter_radius,
                self.tgt_sr,
                resample_sr,
                rms_mix_rate,
                self.version,
                protect,
                f0_file,
            )
            logger.info("Pipeline finished successfully")
            if self.tgt_sr != resample_sr >= 16000:
                tgt_sr = resample_sr
            else:
                tgt_sr = self.tgt_sr
            index_info = (
                "Index:\n%s." % file_index
                if os.path.exists(file_index)
                else "Index not used."
            )
            self.last_exception = None
            return (
                "Success.\n%s\nTime:\nnpy: %.2fs, f0: %.2fs, infer: %.2fs."
                % (index_info, *times),
                (tgt_sr, audio_opt),
            )
        except Exception as exc:  # pylint: disable=broad-except
            self._record_exception(exc)
            info = self.last_exception
            logger.warning(info)
            return f"Inference failed:\n{info}", (None, None)

    def vc_multi(
        self,
        sid,
        dir_path,
        opt_root,
        paths,
        f0_up_key,
        f0_method,
        file_index,
        file_index2,
        index_rate,
        filter_radius,
        resample_sr,
        rms_mix_rate,
        protect,
        format1,
    ):
        if not self.is_ready():
            message = (
                "Model is not loaded. Please load a model before batch conversion."
            )
            logger.warning(message)
            yield message
            return
        try:
            dir_path = (
                dir_path.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
            )  # trim accidental quotes or whitespace
            opt_root = opt_root.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
            os.makedirs(opt_root, exist_ok=True)
            try:
                if dir_path != "":
                    paths = [
                        os.path.join(dir_path, name) for name in os.listdir(dir_path)
                    ]
                else:
                    paths = [path.name for path in paths]
            except:
                traceback.print_exc()
                paths = [path.name for path in paths]
            infos = []
            for path in paths:
                info, opt = self.vc_single(
                    sid,
                    path,
                    f0_up_key,
                    None,
                    f0_method,
                    file_index,
                    file_index2,
                    # file_big_npy,
                    index_rate,
                    filter_radius,
                    resample_sr,
                    rms_mix_rate,
                    protect,
                )
                if "Success" in info:
                    try:
                        tgt_sr, audio_opt = opt
                        if format1 in ["wav", "flac"]:
                            sf.write(
                                "%s/%s.%s"
                                % (opt_root, os.path.basename(path), format1),
                                audio_opt,
                                tgt_sr,
                            )
                        else:
                            path = "%s/%s.%s" % (
                                opt_root,
                                os.path.basename(path),
                                format1,
                            )
                            with BytesIO() as wavf:
                                sf.write(wavf, audio_opt, tgt_sr, format="wav")
                                wavf.seek(0, 0)
                                with open(path, "wb") as outf:
                                    wav2(wavf, outf, format1)
                    except:
                        info += traceback.format_exc()
                infos.append("%s->%s" % (os.path.basename(path), info))
                yield "\n".join(infos)
            yield "\n".join(infos)
        except:
            yield traceback.format_exc()
