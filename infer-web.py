import os
import sys
import pathlib
from dotenv import load_dotenv

now_dir = os.getcwd()
REPO_ROOT = pathlib.Path(now_dir).resolve()
now_dir = str(REPO_ROOT)
sys.path.append(now_dir)
load_dotenv()
from infer.modules.vc.modules import VC
from infer.modules.vc.utils import get_index_path_from_model
from infer.modules.uvr5.modules import uvr
from infer.lib.train.process_ckpt import (
    change_info,
    extract_small_model,
    merge,
    show_info,
)
from i18n.i18n import I18nAuto
from configs.config import Config
from sklearn.cluster import MiniBatchKMeans
import torch, platform
import numpy as np
import gradio as gr
import faiss
import fairseq
import json
from time import sleep
from subprocess import Popen
from random import shuffle
import warnings
import traceback
import threading
import shutil
import logging

logging.getLogger("numba").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

MAC_PLACEHOLDERS = {
    "audio": "/Users/yourname/Downloads/example.wav",
    "index": "/Users/yourname/Downloads/example.index",
    "dir": "/Users/yourname/Downloads/input_audio_dir",
    "model": "/Users/yourname/Downloads/example_model.pth",
}
WINDOWS_PLACEHOLDERS = {
    r"C:\Users\Desktop\audio_example.wav",
    r"C:\Users\Desktop\model_example.index",
    r"C:\Users\Desktop\input_vocal_dir",
}
PLACEHOLDER_STRINGS = set(MAC_PLACEHOLDERS.values()) | WINDOWS_PLACEHOLDERS


def _clean_input(value):
    if value is None:
        return ""
    cleaned = str(value).strip().strip('"').strip("'")
    if cleaned in PLACEHOLDER_STRINGS:
        return ""
    return cleaned


def normalize_path(path_str):
    cleaned = _clean_input(path_str)
    if not cleaned:
        return ""
    expanded = os.path.expanduser(os.path.expandvars(cleaned))
    if not expanded or expanded in PLACEHOLDER_STRINGS:
        return ""
    try:
        path_obj = pathlib.Path(expanded)
        if not path_obj.is_absolute():
            path_obj = (REPO_ROOT / path_obj).resolve(strict=False)
        else:
            path_obj = pathlib.Path(os.path.realpath(str(path_obj)))
        normalized = os.path.normpath(str(path_obj))
    except Exception:
        normalized = os.path.normpath(os.path.join(str(REPO_ROOT), expanded))
    return normalized


def resolve_audio_path(audio_path):
    return normalize_path(audio_path)


def resolve_index_path(text_value, dropdown_value):
    primary = normalize_path(text_value)
    if primary:
        return primary
    secondary = normalize_path(dropdown_value)
    return secondary


def validate_model_path(model_choice, manual_override):
    manual_resolved = normalize_path(manual_override)
    if manual_resolved:
        candidate = manual_resolved
    else:
        cleaned_choice = _clean_input(model_choice)
        if not cleaned_choice:
            return False, "", "No model selected."
        base_root = weight_root or os.path.join(now_dir, "assets/weights")
        candidate = normalize_path(os.path.join(base_root, cleaned_choice))
    if not candidate:
        return False, "", "Model path is empty."
    if not os.path.exists(candidate):
        return False, candidate, f"Model file not found: {candidate}"
    if not candidate.endswith(".pth"):
        return False, candidate, "Model checkpoint must be a .pth file."
    return True, candidate, "Model path validated."


def validate_audio_path(audio_path):
    resolved = resolve_audio_path(audio_path)
    if not resolved:
        return False, "", "Audio path is empty."
    if not os.path.exists(resolved):
        return False, resolved, f"Audio file not found: {resolved}"
    if os.path.isdir(resolved):
        return False, resolved, "Audio path points to a directory."
    return True, resolved, "Audio path validated."


def validate_index_path(index_path):
    resolved = normalize_path(index_path)
    if not resolved:
        return True, "", "Index optional."
    if not os.path.exists(resolved):
        return False, resolved, f"Index file not found: {resolved}"
    if not resolved.endswith(".index"):
        return False, resolved, "Index file must end with .index."
    return True, resolved, "Index path validated."


tmp = os.path.join(now_dir, "TEMP")
shutil.rmtree(tmp, ignore_errors=True)
shutil.rmtree("%s/runtime/Lib/site-packages/infer_pack" % (now_dir), ignore_errors=True)
shutil.rmtree("%s/runtime/Lib/site-packages/uvr5_pack" % (now_dir), ignore_errors=True)
os.makedirs(tmp, exist_ok=True)
os.makedirs(os.path.join(now_dir, "logs"), exist_ok=True)
os.makedirs(os.path.join(now_dir, "assets/weights"), exist_ok=True)
os.environ["TEMP"] = tmp
warnings.filterwarnings("ignore")
torch.manual_seed(114514)


config = Config()
if "mps" in str(config.device).lower():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        logger.warning(
            "MPS device detected. Enabling PYTORCH_ENABLE_MPS_FALLBACK so unsupported ops fall back to CPU."
        )
    logger.warning(
        "PyTorch on MPS does not implement all ops used by Hubert. Falling back to CPU for inference."
    )
    config.device = "cpu"
    config.instead = "cpu"
    config.is_half = False
vc = VC(config)


def collect_diagnostics(audio_path="", index_path="", pitch_extractor=""):
    runtime_state = vc.get_runtime_state()
    audio_resolved = normalize_path(audio_path)
    index_resolved = normalize_path(index_path)
    diagnostics = {
        "cwd_reported": os.getcwd(),
        "normalized_repo_root": str(REPO_ROOT),
        "model_path": runtime_state.get("model_path"),
        "model_loaded": runtime_state.get("model_loaded"),
        "pipeline_ready": runtime_state.get("pipeline_ready"),
        "hubert_loaded": runtime_state.get("hubert_loaded"),
        "rmvpe_loaded": runtime_state.get("rmvpe_loaded"),
        "last_exception": runtime_state.get("last_exception"),
        "audio_path": audio_resolved,
        "audio_path_exists": (
            os.path.exists(audio_resolved) if audio_resolved else False
        ),
        "index_path": index_resolved,
        "index_path_exists": (
            os.path.exists(index_resolved) if index_resolved else False
        ),
        "pitch_extractor": pitch_extractor,
    }
    return diagnostics


def load_selected_model(model_choice, manual_model_path):
    ok, resolved_path, validation_message = validate_model_path(
        model_choice, manual_model_path
    )
    if not ok:
        diagnostics = collect_diagnostics()
        diagnostics["model_validation_message"] = validation_message
        return {
            "ok": False,
            "message": validation_message,
            "resolved_model_path": resolved_path,
            "diagnostics": diagnostics,
        }
    model_metadata = None
    try:
        model_metadata = vc.load_model_by_path(resolved_path)
        message = f"Model loaded successfully: {os.path.basename(resolved_path)}"
        ok = True
    except Exception:
        logger.error("Failed to load model %s", resolved_path)
        message = "Model loading failed. See debug panel for details."
        ok = False
    diagnostics = collect_diagnostics()
    diagnostics["model_validation_message"] = validation_message
    diagnostics["resolved_model_path"] = resolved_path
    return {
        "ok": ok,
        "message": message,
        "resolved_model_path": resolved_path,
        "diagnostics": diagnostics,
        "metadata": model_metadata,
    }


DEFAULT_INFERENCE_STATE = {
    "model_path": "",
    "model_loaded": False,
    "audio_path": "",
    "audio_valid": False,
    "audio_message": "Audio path not set.",
    "index_path": "",
    "index_valid": True,
    "index_message": "Index optional.",
    "index_text": "",
    "index_dropdown": "",
    "pitch_extractor": "rmvpe",
    "status_message": "Select and load a model.",
}


def build_status_summary(state):
    model_path = state.get("model_path") or "None selected"
    loaded = "Loaded" if state.get("model_loaded") else "Not loaded"
    pitch = state.get("pitch_extractor") or "rmvpe"
    audio_path = state.get("audio_path") or "Not set"
    if not state.get("audio_path"):
        audio_status = "not set"
    else:
        audio_status = "valid" if state.get("audio_valid") else "invalid"
    index_path = state.get("index_path") or "Not used"
    if state.get("index_path"):
        index_status = "valid" if state.get("index_valid") else "invalid"
    else:
        index_status = "not used"
    status_message = state.get("status_message") or ""
    lines = [
        f"**Model**: {model_path} ({loaded})",
        f"**Pitch extractor**: {pitch}",
        f"**Audio path**: {audio_path} ({audio_status})",
        f"**Index path**: {index_path} ({index_status})",
    ]
    if status_message:
        lines.append(f"**Status**: {status_message}")
    return "\n".join(lines)


def update_status_state(state, **updates):
    new_state = dict(DEFAULT_INFERENCE_STATE)
    if state:
        new_state.update(state)
    for key, value in updates.items():
        if value is not None:
            new_state[key] = value
    summary = build_status_summary(new_state)
    return summary, new_state


def process_audio_input(audio_value, state):
    valid, resolved, message = validate_audio_path(audio_value)
    updates = {
        "audio_path": resolved,
        "audio_valid": valid,
        "audio_message": message,
    }
    summary, new_state = update_status_state(state, **updates)
    diagnostics = collect_diagnostics(
        audio_path=resolved,
        index_path=new_state.get("index_path"),
        pitch_extractor=new_state.get("pitch_extractor"),
    )
    diagnostics["audio_validation_message"] = message
    return summary, diagnostics, new_state


def process_index_input(text_value, dropdown_value, state):
    text_resolved = normalize_path(text_value)
    dropdown_resolved = normalize_path(dropdown_value)
    effective_path = text_resolved or dropdown_resolved
    valid, resolved, message = validate_index_path(effective_path)
    updates = {
        "index_text": text_value or "",
        "index_dropdown": dropdown_value or "",
        "index_path": resolved,
        "index_valid": valid,
        "index_message": message,
    }
    summary, new_state = update_status_state(state, **updates)
    diagnostics = collect_diagnostics(
        audio_path=new_state.get("audio_path"),
        index_path=resolved,
        pitch_extractor=new_state.get("pitch_extractor"),
    )
    diagnostics["index_validation_message"] = message
    return summary, diagnostics, new_state


def process_pitch_change(pitch_value, state):
    updates = {
        "pitch_extractor": pitch_value or DEFAULT_INFERENCE_STATE["pitch_extractor"]
    }
    summary, new_state = update_status_state(state, **updates)
    diagnostics = collect_diagnostics(
        audio_path=new_state.get("audio_path"),
        index_path=new_state.get("index_path"),
        pitch_extractor=new_state.get("pitch_extractor"),
    )
    return summary, diagnostics, new_state


def handle_model_load_ui(model_choice, manual_path, state):
    result = load_selected_model(model_choice, manual_path)
    updates = {
        "model_loaded": result["ok"],
        "model_path": result["resolved_model_path"] if result["ok"] else "",
        "status_message": result["message"],
    }
    summary, new_state = update_status_state(state, **updates)
    diagnostics = result["diagnostics"]
    if result["ok"]:
        diagnostics["model_status"] = "loaded"
    else:
        diagnostics["model_status"] = "error"
    slider_update = {
        "visible": False,
        "value": 0,
        "__type__": "update",
    }
    metadata = result.get("metadata") or {}
    if result["ok"] and metadata:
        slider_update.update(
            {
                "visible": True,
                "maximum": metadata.get("n_spk", 2333),
                "minimum": 0,
                "step": 1,
                "value": 0,
                "interactive": True,
            }
        )
    visible = vc.if_f0 not in (0, None)
    protect0_update = {"visible": visible, "__type__": "update"}
    protect1_update = {"visible": visible, "__type__": "update"}
    detected_index = ""
    resolved_model = result.get("resolved_model_path")
    if result["ok"] and resolved_model:
        detected_index = (
            get_index_path_from_model(os.path.basename(resolved_model)) or ""
        )
    dropdown_single = gr.update()
    dropdown_batch = gr.update()
    if detected_index and not (state and state.get("index_text")):
        dropdown_single = {"value": detected_index, "__type__": "update"}
        dropdown_batch = {"value": detected_index, "__type__": "update"}
        new_state["index_dropdown"] = detected_index
        new_state["index_path"] = detected_index
        new_state["index_valid"] = True
        new_state["index_message"] = "Index auto-selected."
        summary = build_status_summary(new_state)
        diagnostics["auto_index"] = detected_index
    return (
        summary,
        result["message"],
        diagnostics,
        new_state,
        slider_update,
        protect0_update,
        protect1_update,
        dropdown_single,
        dropdown_batch,
    )


def handle_clear_state_primary(state, current_pitch):
    vc.clear_loaded_model(clear_hubert=True)
    base_state = dict(DEFAULT_INFERENCE_STATE)
    if current_pitch:
        base_state["pitch_extractor"] = current_pitch
    summary, new_state = update_status_state(
        base_state, status_message="State cleared. Load a model to continue."
    )
    diagnostics = collect_diagnostics(
        audio_path=new_state.get("audio_path"),
        index_path=new_state.get("index_path"),
        pitch_extractor=new_state.get("pitch_extractor"),
    )
    diagnostics["status"] = "cleared"
    slider_update = {
        "visible": False,
        "value": 0,
        "__type__": "update",
    }
    sid_update = {"value": None, "__type__": "update"}
    textbox_update = {"value": "", "__type__": "update"}
    dropdown_update = {"value": None, "__type__": "update"}
    return (
        sid_update,
        dict(textbox_update),
        dict(textbox_update),
        dict(textbox_update),
        dropdown_update,
        "",
        None,
        summary,
        "State cleared. Model unloaded.",
        diagnostics,
        new_state,
        slider_update,
    )


def clear_batch_indices():
    textbox_update = {"value": "", "__type__": "update"}
    dropdown_update = {"value": None, "__type__": "update"}
    return textbox_update, dropdown_update


def handle_test_paths(audio_value, index_text, index_dropdown, state):
    _, diag_audio, state_after_audio = process_audio_input(audio_value, state)
    _, diag_index, state_after_index = process_index_input(
        index_text, index_dropdown, state_after_audio
    )
    diag_index["audio_validation_message"] = diag_audio.get("audio_validation_message")
    messages = []
    if not state_after_index.get("model_loaded"):
        messages.append("Model is not loaded.")
    if state_after_index.get("audio_valid"):
        messages.append("Audio path looks good.")
    else:
        messages.append(state_after_index.get("audio_message", "Audio path issue."))
    if state_after_index.get("index_valid"):
        if state_after_index.get("index_path"):
            messages.append("Optional index path looks good.")
        else:
            messages.append("Index path not provided (will run without it).")
    else:
        messages.append(state_after_index.get("index_message", "Index path issue."))
    combined_message = "\n".join(messages)
    summary, final_state = update_status_state(
        state_after_index, status_message=combined_message
    )
    diagnostics = diag_index
    diagnostics["test_paths_message"] = combined_message
    return summary, combined_message, diagnostics, final_state


def handle_single_inference(
    sid,
    input_audio_path,
    f0_up_key,
    f0_file,
    f0_method,
    file_index_text,
    file_index_dropdown,
    index_rate,
    filter_radius,
    resample_sr,
    rms_mix_rate,
    protect,
    state,
):
    current_state = state or dict(DEFAULT_INFERENCE_STATE)
    resolved_index_candidate = resolve_index_path(file_index_text, file_index_dropdown)
    valid_index, resolved_index, index_message = validate_index_path(
        resolved_index_candidate
    )
    audio_valid, resolved_audio, audio_message = validate_audio_path(input_audio_path)
    dropdown_effective = "" if resolved_index else normalize_path(file_index_dropdown)
    new_state_updates = {
        "audio_path": resolved_audio,
        "audio_valid": audio_valid,
        "audio_message": audio_message,
        "index_path": resolved_index,
        "index_valid": valid_index,
        "index_message": index_message,
    }
    summary, new_state = update_status_state(current_state, **new_state_updates)
    diagnostics = collect_diagnostics(
        audio_path=resolved_audio,
        index_path=resolved_index,
        pitch_extractor=new_state.get("pitch_extractor"),
    )
    diagnostics["audio_validation_message"] = audio_message
    diagnostics["index_validation_message"] = index_message
    if not vc.is_ready():
        message = "Model is not loaded. Use Load Model before converting."
        summary, new_state = update_status_state(new_state, status_message=message)
        return message, None, summary, message, diagnostics, new_state
    if not audio_valid:
        summary, new_state = update_status_state(
            new_state, status_message=audio_message
        )
        return audio_message, None, summary, audio_message, diagnostics, new_state
    if not valid_index:
        summary, new_state = update_status_state(
            new_state, status_message=index_message
        )
        return index_message, None, summary, index_message, diagnostics, new_state
    try:
        info, audio_result = vc.vc_single(
            sid,
            resolved_audio,
            f0_up_key,
            f0_file,
            f0_method,
            resolved_index,
            dropdown_effective,
            index_rate,
            filter_radius,
            resample_sr,
            rms_mix_rate,
            protect,
        )
        message = info
        summary, new_state = update_status_state(new_state, status_message=message)
        diagnostics = collect_diagnostics(
            audio_path=resolved_audio,
            index_path=resolved_index,
            pitch_extractor=new_state.get("pitch_extractor"),
        )
        diagnostics["last_inference"] = message
        audio_output = (
            audio_result
            if audio_result
            and isinstance(audio_result, (tuple, list))
            and all(part is not None for part in audio_result)
            else None
        )
        return info, audio_output, summary, message, diagnostics, new_state
    except Exception:
        logger.exception("Inference failed")
        message = "Inference failed. Check diagnostics."
        summary, new_state = update_status_state(new_state, status_message=message)
        diagnostics = collect_diagnostics(
            audio_path=resolved_audio,
            index_path=resolved_index,
            pitch_extractor=new_state.get("pitch_extractor"),
        )
        return message, None, summary, message, diagnostics, new_state


if config.dml == True:

    def forward_dml(ctx, x, scale):
        ctx.scale = scale
        res = x.clone().detach()
        return res

    fairseq.modules.grad_multiply.GradMultiply.forward = forward_dml
i18n = I18nAuto()
logger.info(i18n)
# Detect whether any NVIDIA GPU is available for training/acceleration
ngpu = torch.cuda.device_count()
gpu_infos = []
mem = []
if_gpu_ok = False

if torch.cuda.is_available() or ngpu != 0:
    for i in range(ngpu):
        gpu_name = torch.cuda.get_device_name(i)
        if any(
            value in gpu_name.upper()
            for value in [
                "10",
                "16",
                "20",
                "30",
                "40",
                "A2",
                "A3",
                "A4",
                "P4",
                "A50",
                "500",
                "A60",
                "70",
                "80",
                "90",
                "M4",
                "T4",
                "TITAN",
                "4060",
                "L",
                "6000",
            ]
        ):
            if_gpu_ok = True  # found a supported GPU
            gpu_infos.append("%s\t%s" % (i, gpu_name))
            mem.append(
                int(
                    torch.cuda.get_device_properties(i).total_memory
                    / 1024
                    / 1024
                    / 1024
                    + 0.4
                )
            )
if if_gpu_ok and len(gpu_infos) > 0:
    gpu_info = "\n".join(gpu_infos)
    default_batch_size = min(mem) // 2
else:
    gpu_info = i18n("No compatible NVIDIA GPU detected.")
    default_batch_size = 1
gpus = "-".join([i[0] for i in gpu_infos])


class ToolButton(gr.Button, gr.components.FormComponent):
    """Small button with single emoji as text, fits inside gradio forms"""

    def __init__(self, **kwargs):
        super().__init__(variant="tool", **kwargs)

    def get_block_name(self):
        return "button"


weight_root = os.getenv("weight_root")
weight_uvr5_root = os.getenv("weight_uvr5_root")
index_root = os.getenv("index_root")
outside_index_root = os.getenv("outside_index_root")


def find_model_choices():
    search_root = weight_root or os.path.join(now_dir, "assets/weights")
    if not search_root or not os.path.exists(search_root):
        return []
    return sorted([name for name in os.listdir(search_root) if name.endswith(".pth")])


def gather_index_paths():
    paths = set()
    for root_dir in [index_root, outside_index_root]:
        if not root_dir or not os.path.exists(root_dir):
            continue
        for root, _, files in os.walk(root_dir, topdown=False):
            for name in files:
                if name.endswith(".index") and "trained" not in name:
                    paths.add(os.path.normpath(os.path.join(root, name)))
    return sorted(paths)


names = find_model_choices()
index_paths = gather_index_paths()
uvr5_names = []
for name in os.listdir(weight_uvr5_root):
    if name.endswith(".pth") or "onnx" in name:
        uvr5_names.append(name.replace(".pth", ""))


def change_choices():
    model_choices = find_model_choices()
    index_choices = gather_index_paths()
    return {"choices": sorted(model_choices), "__type__": "update"}, {
        "choices": index_choices,
        "__type__": "update",
    }


def refresh_index_dropdowns():
    index_choices = gather_index_paths()
    update_payload = {"choices": index_choices, "__type__": "update"}
    return dict(update_payload), dict(update_payload)


def refresh_all_lists():
    model_update, index_update = change_choices()
    return model_update, dict(index_update), dict(index_update)


def export_onnx(ModelPath, ExportedPath):
    from infer.modules.onnx.export import export_onnx as eo

    eo(ModelPath, ExportedPath)


sr_dict = {
    "32k": 32000,
    "40k": 40000,
    "48k": 48000,
}


def if_done(done, p):
    while 1:
        if p.poll() is None:
            sleep(0.5)
        else:
            break
    done[0] = True


def if_done_multi(done, ps):
    while 1:
        # Keep waiting while any subprocess is still running
        flag = 1
        for p in ps:
            if p.poll() is None:
                flag = 0
                sleep(0.5)
                break
        if flag == 1:
            break
    done[0] = True


def preprocess_dataset(trainset_dir, exp_dir, sr, n_p):
    sr = sr_dict[sr]
    os.makedirs("%s/logs/%s" % (now_dir, exp_dir), exist_ok=True)
    f = open("%s/logs/%s/preprocess.log" % (now_dir, exp_dir), "w")
    f.close()
    cmd = '"%s" infer/modules/train/preprocess.py "%s" %s %s "%s/logs/%s" %s %.1f' % (
        config.python_cmd,
        trainset_dir,
        sr,
        n_p,
        now_dir,
        exp_dir,
        config.noparallel,
        config.preprocess_per,
    )
    logger.info("Execute: " + cmd)
    # , stdin=PIPE, stdout=PIPE,stderr=PIPE,cwd=now_dir
    p = Popen(cmd, shell=True)
    # Gradio buffers subprocess output; continuously read the log file instead.
    done = [False]
    threading.Thread(
        target=if_done,
        args=(
            done,
            p,
        ),
    ).start()
    while 1:
        with open("%s/logs/%s/preprocess.log" % (now_dir, exp_dir), "r") as f:
            yield (f.read())
        sleep(1)
        if done[0]:
            break
    with open("%s/logs/%s/preprocess.log" % (now_dir, exp_dir), "r") as f:
        log = f.read()
    logger.info(log)
    yield log


# but2.click(extract_f0,[gpus6,np7,f0method8,if_f0_3,trainset_dir4],[info2])
def extract_f0_feature(gpus, n_p, f0method, if_f0, exp_dir, version19, gpus_rmvpe):
    gpus = gpus.split("-")
    os.makedirs("%s/logs/%s" % (now_dir, exp_dir), exist_ok=True)
    f = open("%s/logs/%s/extract_f0_feature.log" % (now_dir, exp_dir), "w")
    f.close()
    if if_f0:
        if f0method != "rmvpe_gpu":
            cmd = (
                '"%s" infer/modules/train/extract/extract_f0_print.py "%s/logs/%s" %s %s'
                % (
                    config.python_cmd,
                    now_dir,
                    exp_dir,
                    n_p,
                    f0method,
                )
            )
            logger.info("Execute: " + cmd)
            p = Popen(
                cmd, shell=True, cwd=now_dir
            )  # , stdin=PIPE, stdout=PIPE,stderr=PIPE
            # Gradio buffers subprocess output; stream by reading the log file.
            done = [False]
            threading.Thread(
                target=if_done,
                args=(
                    done,
                    p,
                ),
            ).start()
        else:
            if gpus_rmvpe != "-":
                gpus_rmvpe = gpus_rmvpe.split("-")
                leng = len(gpus_rmvpe)
                ps = []
                for idx, n_g in enumerate(gpus_rmvpe):
                    cmd = (
                        '"%s" infer/modules/train/extract/extract_f0_rmvpe.py %s %s %s "%s/logs/%s" %s '
                        % (
                            config.python_cmd,
                            leng,
                            idx,
                            n_g,
                            now_dir,
                            exp_dir,
                            config.is_half,
                        )
                    )
                    logger.info("Execute: " + cmd)
                    p = Popen(
                        cmd, shell=True, cwd=now_dir
                    )  # , shell=True, stdin=PIPE, stdout=PIPE, stderr=PIPE, cwd=now_dir
                    ps.append(p)
                # Gradio buffers subprocess output; stream by reading the log file.
                done = [False]
                threading.Thread(
                    target=if_done_multi,  #
                    args=(
                        done,
                        ps,
                    ),
                ).start()
            else:
                cmd = (
                    config.python_cmd
                    + ' infer/modules/train/extract/extract_f0_rmvpe_dml.py "%s/logs/%s" '
                    % (
                        now_dir,
                        exp_dir,
                    )
                )
                logger.info("Execute: " + cmd)
                p = Popen(
                    cmd, shell=True, cwd=now_dir
                )  # , shell=True, stdin=PIPE, stdout=PIPE, stderr=PIPE, cwd=now_dir
                p.wait()
                done = [True]
        while 1:
            with open(
                "%s/logs/%s/extract_f0_feature.log" % (now_dir, exp_dir), "r"
            ) as f:
                yield (f.read())
            sleep(1)
            if done[0]:
                break
        with open("%s/logs/%s/extract_f0_feature.log" % (now_dir, exp_dir), "r") as f:
            log = f.read()
        logger.info(log)
        yield log
    # Launch multiple processes for different dataset splits
    """
    n_part=int(sys.argv[1])
    i_part=int(sys.argv[2])
    i_gpu=sys.argv[3]
    exp_dir=sys.argv[4]
    os.environ["CUDA_VISIBLE_DEVICES"]=str(i_gpu)
    """
    leng = len(gpus)
    ps = []
    for idx, n_g in enumerate(gpus):
        cmd = (
            '"%s" infer/modules/train/extract_feature_print.py %s %s %s %s "%s/logs/%s" %s %s'
            % (
                config.python_cmd,
                config.device,
                leng,
                idx,
                n_g,
                now_dir,
                exp_dir,
                version19,
                config.is_half,
            )
        )
        logger.info("Execute: " + cmd)
        p = Popen(
            cmd, shell=True, cwd=now_dir
        )  # , shell=True, stdin=PIPE, stdout=PIPE, stderr=PIPE, cwd=now_dir
        ps.append(p)
    # Gradio buffers subprocess output; stream by reading the log file.
    done = [False]
    threading.Thread(
        target=if_done_multi,
        args=(
            done,
            ps,
        ),
    ).start()
    while 1:
        with open("%s/logs/%s/extract_f0_feature.log" % (now_dir, exp_dir), "r") as f:
            yield (f.read())
        sleep(1)
        if done[0]:
            break
    with open("%s/logs/%s/extract_f0_feature.log" % (now_dir, exp_dir), "r") as f:
        log = f.read()
    logger.info(log)
    yield log


def get_pretrained_models(path_str, f0_str, sr2):
    if_pretrained_generator_exist = os.access(
        "assets/pretrained%s/%sG%s.pth" % (path_str, f0_str, sr2), os.F_OK
    )
    if_pretrained_discriminator_exist = os.access(
        "assets/pretrained%s/%sD%s.pth" % (path_str, f0_str, sr2), os.F_OK
    )
    if not if_pretrained_generator_exist:
        logger.warning(
            "assets/pretrained%s/%sG%s.pth not exist, will not use pretrained model",
            path_str,
            f0_str,
            sr2,
        )
    if not if_pretrained_discriminator_exist:
        logger.warning(
            "assets/pretrained%s/%sD%s.pth not exist, will not use pretrained model",
            path_str,
            f0_str,
            sr2,
        )
    return (
        (
            "assets/pretrained%s/%sG%s.pth" % (path_str, f0_str, sr2)
            if if_pretrained_generator_exist
            else ""
        ),
        (
            "assets/pretrained%s/%sD%s.pth" % (path_str, f0_str, sr2)
            if if_pretrained_discriminator_exist
            else ""
        ),
    )


def change_sr2(sr2, if_f0_3, version19):
    path_str = "" if version19 == "v1" else "_v2"
    f0_str = "f0" if if_f0_3 else ""
    return get_pretrained_models(path_str, f0_str, sr2)


def change_version19(sr2, if_f0_3, version19):
    path_str = "" if version19 == "v1" else "_v2"
    if sr2 == "32k" and version19 == "v1":
        sr2 = "40k"
    to_return_sr2 = (
        {"choices": ["40k", "48k"], "__type__": "update", "value": sr2}
        if version19 == "v1"
        else {"choices": ["40k", "48k", "32k"], "__type__": "update", "value": sr2}
    )
    f0_str = "f0" if if_f0_3 else ""
    return (
        *get_pretrained_models(path_str, f0_str, sr2),
        to_return_sr2,
    )


def change_f0(if_f0_3, sr2, version19):  # f0method8,pretrained_G14,pretrained_D15
    path_str = "" if version19 == "v1" else "_v2"
    return (
        {"visible": if_f0_3, "__type__": "update"},
        {"visible": if_f0_3, "__type__": "update"},
        *get_pretrained_models(path_str, "f0" if if_f0_3 == True else "", sr2),
    )


# but3.click(click_train,[exp_dir1,sr2,if_f0_3,save_epoch10,total_epoch11,batch_size12,if_save_latest13,pretrained_G14,pretrained_D15,gpus16])
def click_train(
    exp_dir1,
    sr2,
    if_f0_3,
    spk_id5,
    save_epoch10,
    total_epoch11,
    batch_size12,
    if_save_latest13,
    pretrained_G14,
    pretrained_D15,
    gpus16,
    if_cache_gpu17,
    if_save_every_weights18,
    version19,
):
    # Generate the training file list
    exp_dir = "%s/logs/%s" % (now_dir, exp_dir1)
    os.makedirs(exp_dir, exist_ok=True)
    gt_wavs_dir = "%s/0_gt_wavs" % (exp_dir)
    feature_dir = (
        "%s/3_feature256" % (exp_dir)
        if version19 == "v1"
        else "%s/3_feature768" % (exp_dir)
    )
    if if_f0_3:
        f0_dir = "%s/2a_f0" % (exp_dir)
        f0nsf_dir = "%s/2b-f0nsf" % (exp_dir)
        names = (
            set([name.split(".")[0] for name in os.listdir(gt_wavs_dir)])
            & set([name.split(".")[0] for name in os.listdir(feature_dir)])
            & set([name.split(".")[0] for name in os.listdir(f0_dir)])
            & set([name.split(".")[0] for name in os.listdir(f0nsf_dir)])
        )
    else:
        names = set([name.split(".")[0] for name in os.listdir(gt_wavs_dir)]) & set(
            [name.split(".")[0] for name in os.listdir(feature_dir)]
        )
    opt = []
    for name in names:
        if if_f0_3:
            opt.append(
                "%s/%s.wav|%s/%s.npy|%s/%s.wav.npy|%s/%s.wav.npy|%s"
                % (
                    gt_wavs_dir.replace("\\", "\\\\"),
                    name,
                    feature_dir.replace("\\", "\\\\"),
                    name,
                    f0_dir.replace("\\", "\\\\"),
                    name,
                    f0nsf_dir.replace("\\", "\\\\"),
                    name,
                    spk_id5,
                )
            )
        else:
            opt.append(
                "%s/%s.wav|%s/%s.npy|%s"
                % (
                    gt_wavs_dir.replace("\\", "\\\\"),
                    name,
                    feature_dir.replace("\\", "\\\\"),
                    name,
                    spk_id5,
                )
            )
    fea_dim = 256 if version19 == "v1" else 768
    if if_f0_3:
        for _ in range(2):
            opt.append(
                "%s/logs/mute/0_gt_wavs/mute%s.wav|%s/logs/mute/3_feature%s/mute.npy|%s/logs/mute/2a_f0/mute.wav.npy|%s/logs/mute/2b-f0nsf/mute.wav.npy|%s"
                % (now_dir, sr2, now_dir, fea_dim, now_dir, now_dir, spk_id5)
            )
    else:
        for _ in range(2):
            opt.append(
                "%s/logs/mute/0_gt_wavs/mute%s.wav|%s/logs/mute/3_feature%s/mute.npy|%s"
                % (now_dir, sr2, now_dir, fea_dim, spk_id5)
            )
    shuffle(opt)
    with open("%s/filelist.txt" % exp_dir, "w") as f:
        f.write("\n".join(opt))
    logger.debug("Write filelist done")
    # Prepare config if missing
    # cmd = python_cmd + " train_nsf_sim_cache_sid_load_pretrain.py -e mi-test -sr 40k -f0 1 -bs 4 -g 0 -te 10 -se 5 -pg pretrained/f0G40k.pth -pd pretrained/f0D40k.pth -l 1 -c 0"
    logger.info("Use gpus: %s", str(gpus16))
    if pretrained_G14 == "":
        logger.info("No pretrained Generator")
    if pretrained_D15 == "":
        logger.info("No pretrained Discriminator")
    if version19 == "v1" or sr2 == "40k":
        config_path = "v1/%s.json" % sr2
    else:
        config_path = "v2/%s.json" % sr2
    config_save_path = os.path.join(exp_dir, "config.json")
    if not pathlib.Path(config_save_path).exists():
        with open(config_save_path, "w", encoding="utf-8") as f:
            json.dump(
                config.json_config[config_path],
                f,
                ensure_ascii=False,
                indent=4,
                sort_keys=True,
            )
            f.write("\n")
    if gpus16:
        cmd = (
            '"%s" infer/modules/train/train.py -e "%s" -sr %s -f0 %s -bs %s -g %s -te %s -se %s %s %s -l %s -c %s -sw %s -v %s'
            % (
                config.python_cmd,
                exp_dir1,
                sr2,
                1 if if_f0_3 else 0,
                batch_size12,
                gpus16,
                total_epoch11,
                save_epoch10,
                "-pg %s" % pretrained_G14 if pretrained_G14 != "" else "",
                "-pd %s" % pretrained_D15 if pretrained_D15 != "" else "",
                1 if if_save_latest13 == i18n("Yes") else 0,
                1 if if_cache_gpu17 == i18n("Yes") else 0,
                1 if if_save_every_weights18 == i18n("Yes") else 0,
                version19,
            )
        )
    else:
        cmd = (
            '"%s" infer/modules/train/train.py -e "%s" -sr %s -f0 %s -bs %s -te %s -se %s %s %s -l %s -c %s -sw %s -v %s'
            % (
                config.python_cmd,
                exp_dir1,
                sr2,
                1 if if_f0_3 else 0,
                batch_size12,
                total_epoch11,
                save_epoch10,
                "-pg %s" % pretrained_G14 if pretrained_G14 != "" else "",
                "-pd %s" % pretrained_D15 if pretrained_D15 != "" else "",
                1 if if_save_latest13 == i18n("Yes") else 0,
                1 if if_cache_gpu17 == i18n("Yes") else 0,
                1 if if_save_every_weights18 == i18n("Yes") else 0,
                version19,
            )
        )
    logger.info("Execute: " + cmd)
    p = Popen(cmd, shell=True, cwd=now_dir)
    p.wait()
    return "Training complete. Review the console log or logs/<experiment>/train.log for details."


# but4.click(train_index, [exp_dir1], info3)
def train_index(exp_dir1, version19):
    # exp_dir = "%s/logs/%s" % (now_dir, exp_dir1)
    exp_dir = "logs/%s" % (exp_dir1)
    os.makedirs(exp_dir, exist_ok=True)
    feature_dir = (
        "%s/3_feature256" % (exp_dir)
        if version19 == "v1"
        else "%s/3_feature768" % (exp_dir)
    )
    if not os.path.exists(feature_dir):
        return "Please extract features first!"
    listdir_res = list(os.listdir(feature_dir))
    if len(listdir_res) == 0:
        return "Please extract features first!"
    infos = []
    npys = []
    for name in sorted(listdir_res):
        phone = np.load("%s/%s" % (feature_dir, name))
        npys.append(phone)
    big_npy = np.concatenate(npys, 0)
    big_npy_idx = np.arange(big_npy.shape[0])
    np.random.shuffle(big_npy_idx)
    big_npy = big_npy[big_npy_idx]
    if big_npy.shape[0] > 2e5:
        infos.append("Trying doing kmeans %s shape to 10k centers." % big_npy.shape[0])
        yield "\n".join(infos)
        try:
            big_npy = (
                MiniBatchKMeans(
                    n_clusters=10000,
                    verbose=True,
                    batch_size=256 * config.n_cpu,
                    compute_labels=False,
                    init="random",
                )
                .fit(big_npy)
                .cluster_centers_
            )
        except:
            info = traceback.format_exc()
            logger.info(info)
            infos.append(info)
            yield "\n".join(infos)

    np.save("%s/total_fea.npy" % exp_dir, big_npy)
    n_ivf = min(int(16 * np.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39)
    infos.append("%s,%s" % (big_npy.shape, n_ivf))
    yield "\n".join(infos)
    index = faiss.index_factory(256 if version19 == "v1" else 768, "IVF%s,Flat" % n_ivf)
    # index = faiss.index_factory(256if version19=="v1"else 768, "IVF%s,PQ128x4fs,RFlat"%n_ivf)
    infos.append("training")
    yield "\n".join(infos)
    index_ivf = faiss.extract_index_ivf(index)  #
    index_ivf.nprobe = 1
    index.train(big_npy)
    faiss.write_index(
        index,
        "%s/trained_IVF%s_Flat_nprobe_%s_%s_%s.index"
        % (exp_dir, n_ivf, index_ivf.nprobe, exp_dir1, version19),
    )
    infos.append("adding")
    yield "\n".join(infos)
    batch_size_add = 8192
    for i in range(0, big_npy.shape[0], batch_size_add):
        index.add(big_npy[i : i + batch_size_add])
    faiss.write_index(
        index,
        "%s/added_IVF%s_Flat_nprobe_%s_%s_%s.index"
        % (exp_dir, n_ivf, index_ivf.nprobe, exp_dir1, version19),
    )
    infos.append(
        "Successfully built index added_IVF%s_Flat_nprobe_%s_%s_%s.index"
        % (n_ivf, index_ivf.nprobe, exp_dir1, version19)
    )
    try:
        link = os.link if platform.system() == "Windows" else os.symlink
        link(
            "%s/added_IVF%s_Flat_nprobe_%s_%s_%s.index"
            % (exp_dir, n_ivf, index_ivf.nprobe, exp_dir1, version19),
            "%s/%s_IVF%s_Flat_nprobe_%s_%s_%s.index"
            % (
                outside_index_root,
                exp_dir1,
                n_ivf,
                index_ivf.nprobe,
                exp_dir1,
                version19,
            ),
        )
        infos.append("Linked index to external folder %s" % (outside_index_root))
    except:
        infos.append(
            "Failed to link index to external folder %s" % (outside_index_root)
        )

    # faiss.write_index(index, '%s/added_IVF%s_Flat_FastScan_%s.index'%(exp_dir,n_ivf,version19))
    # infos.append("Successfully built added_IVF%s_Flat_FastScan_%s.index"%(n_ivf,version19))
    yield "\n".join(infos)


# but5.click(train1key, [exp_dir1, sr2, if_f0_3, trainset_dir4, spk_id5, gpus6, np7, f0method8, save_epoch10, total_epoch11, batch_size12, if_save_latest13, pretrained_G14, pretrained_D15, gpus16, if_cache_gpu17], info3)
def train1key(
    exp_dir1,
    sr2,
    if_f0_3,
    trainset_dir4,
    spk_id5,
    np7,
    f0method8,
    save_epoch10,
    total_epoch11,
    batch_size12,
    if_save_latest13,
    pretrained_G14,
    pretrained_D15,
    gpus16,
    if_cache_gpu17,
    if_save_every_weights18,
    version19,
    gpus_rmvpe,
):
    infos = []

    def get_info_str(strr):
        infos.append(strr)
        return "\n".join(infos)

    # Step 1: preprocess data
    yield get_info_str(i18n("Step 1: preprocessing dataset"))
    [get_info_str(_) for _ in preprocess_dataset(trainset_dir4, exp_dir1, sr2, np7)]

    # Step 2: extract F0/features
    yield get_info_str(i18n("Step 2: extracting F0 and features"))
    [
        get_info_str(_)
        for _ in extract_f0_feature(
            gpus16, np7, f0method8, if_f0_3, exp_dir1, version19, gpus_rmvpe
        )
    ]

    # Step 3: train model
    yield get_info_str(i18n("Step 3a: training model"))
    click_train(
        exp_dir1,
        sr2,
        if_f0_3,
        spk_id5,
        save_epoch10,
        total_epoch11,
        batch_size12,
        if_save_latest13,
        pretrained_G14,
        pretrained_D15,
        gpus16,
        if_cache_gpu17,
        if_save_every_weights18,
        version19,
    )
    yield get_info_str(
        i18n(
            "Training complete. Check the console or experiment train.log for details."
        )
    )

    # Step 3b: train index
    [get_info_str(_) for _ in train_index(exp_dir1, version19)]
    yield get_info_str(i18n("Pipeline finished!"))


#                    ckpt_path2.change(change_info_,[ckpt_path2],[sr__,if_f0__])
def change_info_(ckpt_path):
    if not os.path.exists(ckpt_path.replace(os.path.basename(ckpt_path), "train.log")):
        return {"__type__": "update"}, {"__type__": "update"}, {"__type__": "update"}
    try:
        with open(
            ckpt_path.replace(os.path.basename(ckpt_path), "train.log"), "r"
        ) as f:
            info = eval(f.read().strip("\n").split("\n")[0].split("\t")[-1])
            sr, f0 = info["sample_rate"], info["if_f0"]
            version = "v2" if ("version" in info and info["version"] == "v2") else "v1"
            return sr, str(f0), version
    except:
        traceback.print_exc()
        return {"__type__": "update"}, {"__type__": "update"}, {"__type__": "update"}


F0GPUVisible = config.dml == False


def change_f0_method(f0method8):
    if f0method8 == "rmvpe_gpu":
        visible = F0GPUVisible
    else:
        visible = False
    return {"visible": visible, "__type__": "update"}


with gr.Blocks(title="RVC WebUI") as app:
    gr.Markdown("## RVC WebUI")
    gr.Markdown(
        value=i18n(
            "This project is released under the MIT License. The authors do not accept any responsibility for how it is used, and anyone running or distributing audio converted by this tool assumes all liability. See the LICENSE file in the root folder for details. If you do not accept these terms, you may not use or reference any code or assets from this repository."
        )
    )
    with gr.Tabs():
        with gr.TabItem(i18n("Inference")):
            inference_state = gr.State(dict(DEFAULT_INFERENCE_STATE))
            status_summary = gr.Markdown(
                value=build_status_summary(DEFAULT_INFERENCE_STATE)
            )
            model_status = gr.Markdown(value=i18n("Model not loaded yet."))
            with gr.Accordion(i18n("Debug / Diagnostics"), open=False):
                diagnostics_output = gr.JSON(
                    label=i18n("Diagnostics"),
                    value=collect_diagnostics(
                        pitch_extractor=DEFAULT_INFERENCE_STATE["pitch_extractor"]
                    ),
                )
            with gr.Row():
                sid0 = gr.Dropdown(
                    label=i18n("Voice model"), choices=sorted(names), interactive=True
                )
                model_path_override = gr.Textbox(
                    label=i18n("Model path override (optional, absolute or relative)"),
                    value="",
                    placeholder=MAC_PLACEHOLDERS["model"],
                )
                load_model_button = gr.Button(i18n("Load Model"), variant="primary")
                refresh_button = gr.Button(
                    i18n("Refresh model/index lists"), variant="secondary"
                )
                clear_state_button = gr.Button(
                    i18n("Clear stale state"), variant="secondary"
                )
            spk_item = gr.Slider(
                minimum=0,
                maximum=2333,
                step=1,
                label=i18n("Speaker ID"),
                value=0,
                visible=False,
                interactive=True,
            )
            with gr.TabItem(i18n("Single Convert")):
                with gr.Group():
                    with gr.Row():
                        with gr.Column():
                            vc_transform0 = gr.Number(
                                label=i18n(
                                    "Pitch shift (semitones, +12/-12 one octave)"
                                ),
                                value=0,
                            )
                            input_audio0 = gr.Textbox(
                                label=i18n("Input audio path"),
                                placeholder=MAC_PLACEHOLDERS["audio"],
                                value="",
                            )
                            file_index1 = gr.Textbox(
                                label=i18n(
                                    "Feature index path (use dropdown if left empty)"
                                ),
                                placeholder=MAC_PLACEHOLDERS["index"],
                                value="",
                                interactive=True,
                            )
                            file_index2 = gr.Dropdown(
                                label=i18n("Discovered feature indices"),
                                choices=sorted(index_paths),
                                interactive=True,
                                allow_custom_value=True,
                            )
                            browse_indices_button = gr.Button(
                                i18n("Browse / refresh indices"), variant="secondary"
                            )
                            f0method0 = gr.Radio(
                                label=i18n(
                                    "Pitch extraction method (pm is fast, harvest low-frequency friendly, crepe GPU heavy, rmvpe highest quality)"
                                ),
                                choices=(
                                    ["pm", "harvest", "crepe", "rmvpe"]
                                    if config.dml == False
                                    else ["pm", "harvest", "rmvpe"]
                                ),
                                value="rmvpe",
                                interactive=True,
                            )

                        with gr.Column():
                            resample_sr0 = gr.Slider(
                                minimum=0,
                                maximum=48000,
                                label=i18n(
                                    "Post-process resample rate (0 keeps native)"
                                ),
                                value=0,
                                step=1,
                                interactive=True,
                            )
                            rms_mix_rate0 = gr.Slider(
                                minimum=0,
                                maximum=1,
                                label=i18n(
                                    "Blend between source RMS envelope and output envelope"
                                ),
                                value=0.25,
                                interactive=True,
                            )
                            protect0 = gr.Slider(
                                minimum=0,
                                maximum=0.5,
                                label=i18n(
                                    "Protect plosives/breath (0.5 disables, lower increases protection but weakens index effect)"
                                ),
                                value=0.33,
                                step=0.01,
                                interactive=True,
                            )
                            filter_radius0 = gr.Slider(
                                minimum=0,
                                maximum=7,
                                label=i18n(
                                    "Median filter radius for harvest F0 (>=3 smooths voicing glitches)"
                                ),
                                value=3,
                                step=1,
                                interactive=True,
                            )
                            index_rate1 = gr.Slider(
                                minimum=0,
                                maximum=1,
                                label=i18n("Index blend ratio"),
                                value=0.75,
                                interactive=True,
                            )
                            f0_file = gr.File(
                                label=i18n("Optional custom F0 curve (CSV time,value)"),
                                visible=False,
                            )

                            # file_big_npy1 = gr.Textbox(
                            #     label=i18n("Feature file path"),
                            #     value="E:\\codes\py39\\vits_vc_gpu_train\\logs\\mi-test-1key\\total_fea.npy",
                            #     interactive=True,
                            # )
                with gr.Group():
                    with gr.Column():
                        with gr.Row():
                            but0 = gr.Button(i18n("Convert"), variant="primary")
                            test_paths_button = gr.Button(
                                i18n("Test paths"), variant="secondary"
                            )
                        with gr.Row():
                            vc_output1 = gr.Textbox(label=i18n("Status / logs"))
                            vc_output2 = gr.Audio(
                                label=i18n("Converted audio (download via menu)")
                            )

                        but0.click(
                            handle_single_inference,
                            [
                                spk_item,
                                input_audio0,
                                vc_transform0,
                                f0_file,
                                f0method0,
                                file_index1,
                                file_index2,
                                index_rate1,
                                filter_radius0,
                                resample_sr0,
                                rms_mix_rate0,
                                protect0,
                                inference_state,
                            ],
                            [
                                vc_output1,
                                vc_output2,
                                status_summary,
                                model_status,
                                diagnostics_output,
                                inference_state,
                            ],
                            api_name="infer_convert",
                        )
            with gr.TabItem(i18n("Batch Convert")):
                gr.Markdown(
                    value=i18n(
                        "Batch convert by pointing to a folder of audio files or uploading multiple files. Converted audio is written to the specified output directory (default: opt)."
                    )
                )
                with gr.Row():
                    with gr.Column():
                        vc_transform1 = gr.Number(
                            label=i18n("Pitch shift (semitones)"),
                            value=0,
                        )
                        opt_input = gr.Textbox(
                            label=i18n("Output directory"), value="opt"
                        )
                        file_index3 = gr.Textbox(
                            label=i18n("Feature index path (optional)"),
                            value="",
                            placeholder=MAC_PLACEHOLDERS["index"],
                            interactive=True,
                        )
                        file_index4 = gr.Dropdown(
                            label=i18n("Discovered feature indices"),
                            choices=sorted(index_paths),
                            interactive=True,
                            allow_custom_value=True,
                        )
                        f0method1 = gr.Radio(
                            label=i18n(
                                "Pitch extraction method (pm=fast, harvest=slow accurate, crepe=GPU heavy, rmvpe=best)"
                            ),
                            choices=(
                                ["pm", "harvest", "crepe", "rmvpe"]
                                if config.dml == False
                                else ["pm", "harvest", "rmvpe"]
                            ),
                            value="rmvpe",
                            interactive=True,
                        )
                        format1 = gr.Radio(
                            label=i18n("Output audio format"),
                            choices=["wav", "flac", "mp3", "m4a"],
                            value="wav",
                            interactive=True,
                        )

                        # file_big_npy2 = gr.Textbox(
                        #     label=i18n("Feature file path"),
                        #     value="E:\\codes\\py39\\vits_vc_gpu_train\\logs\\mi-test-1key\\total_fea.npy",
                        #     interactive=True,
                        # )

                    with gr.Column():
                        resample_sr1 = gr.Slider(
                            minimum=0,
                            maximum=48000,
                            label=i18n("Post-process resample rate (0 keeps native)"),
                            value=0,
                            step=1,
                            interactive=True,
                        )
                        rms_mix_rate1 = gr.Slider(
                            minimum=0,
                            maximum=1,
                            label=i18n(
                                "Blend between source RMS envelope and output envelope"
                            ),
                            value=1,
                            interactive=True,
                        )
                        protect1 = gr.Slider(
                            minimum=0,
                            maximum=0.5,
                            label=i18n(
                                "Protect plosives/breath (0.5 disables, lower increases protection)"
                            ),
                            value=0.33,
                            step=0.01,
                            interactive=True,
                        )
                        filter_radius1 = gr.Slider(
                            minimum=0,
                            maximum=7,
                            label=i18n("Median filter radius for harvest F0"),
                            value=3,
                            step=1,
                            interactive=True,
                        )
                        index_rate2 = gr.Slider(
                            minimum=0,
                            maximum=1,
                            label=i18n("Index blend ratio"),
                            value=1,
                            interactive=True,
                        )
                with gr.Row():
                    dir_input = gr.Textbox(
                        label=i18n("Input folder containing audio to convert"),
                        placeholder=MAC_PLACEHOLDERS["dir"],
                    )
                    inputs = gr.File(
                        file_count="multiple",
                        label=i18n(
                            "Or upload multiple files (folder input takes priority)"
                        ),
                    )

                with gr.Row():
                    but1 = gr.Button(i18n("Convert batch"), variant="primary")
                    vc_output3 = gr.Textbox(label=i18n("Status / logs"))

                    but1.click(
                        vc.vc_multi,
                        [
                            spk_item,
                            dir_input,
                            opt_input,
                            inputs,
                            vc_transform1,
                            f0method1,
                            file_index3,
                            file_index4,
                            # file_big_npy2,
                            index_rate2,
                            filter_radius1,
                            resample_sr1,
                            rms_mix_rate1,
                            protect1,
                            format1,
                        ],
                        [vc_output3],
                        api_name="infer_convert_batch",
                    )
                load_model_button.click(
                    fn=handle_model_load_ui,
                    inputs=[sid0, model_path_override, inference_state],
                    outputs=[
                        status_summary,
                        model_status,
                        diagnostics_output,
                        inference_state,
                        spk_item,
                        protect0,
                        protect1,
                        file_index2,
                        file_index4,
                    ],
                    api_name="infer_load_model",
                )
                clear_state_button.click(
                    fn=handle_clear_state_primary,
                    inputs=[inference_state, f0method0],
                    outputs=[
                        sid0,
                        model_path_override,
                        input_audio0,
                        file_index1,
                        file_index2,
                        vc_output1,
                        vc_output2,
                        status_summary,
                        model_status,
                        diagnostics_output,
                        inference_state,
                        spk_item,
                    ],
                    api_name="infer_clear_state",
                )
                clear_state_button.click(
                    fn=clear_batch_indices,
                    inputs=[],
                    outputs=[file_index3, file_index4],
                )
                refresh_button.click(
                    fn=refresh_all_lists,
                    inputs=[],
                    outputs=[sid0, file_index2, file_index4],
                    api_name="infer_refresh",
                )
                browse_indices_button.click(
                    fn=refresh_index_dropdowns,
                    inputs=[],
                    outputs=[file_index2, file_index4],
                    api_name="infer_refresh_indices",
                )
                input_audio0.change(
                    fn=process_audio_input,
                    inputs=[input_audio0, inference_state],
                    outputs=[status_summary, diagnostics_output, inference_state],
                )
                file_index1.change(
                    fn=process_index_input,
                    inputs=[file_index1, file_index2, inference_state],
                    outputs=[status_summary, diagnostics_output, inference_state],
                )
                file_index2.change(
                    fn=process_index_input,
                    inputs=[file_index1, file_index2, inference_state],
                    outputs=[status_summary, diagnostics_output, inference_state],
                )
                f0method0.change(
                    fn=process_pitch_change,
                    inputs=[f0method0, inference_state],
                    outputs=[status_summary, diagnostics_output, inference_state],
                )
                test_paths_button.click(
                    fn=handle_test_paths,
                    inputs=[input_audio0, file_index1, file_index2, inference_state],
                    outputs=[
                        status_summary,
                        model_status,
                        diagnostics_output,
                        inference_state,
                    ],
                    api_name="infer_test_paths",
                )
        with gr.TabItem(i18n("Vocal / Accompaniment Separation")):
            with gr.Group():
                gr.Markdown(
                    value=i18n(
                        "Batch vocal/accompaniment separation powered by UVR5. Choose a folder containing your songs (e.g. /Users/me/Music/songs). Model categories: (1) vocal-preserving models (HP2/HP3) keep leads while dropping backing; (2) lead-vocal-only model HP5 for tracks with harmonies; (3) dereverb/delay models (MDX-Net dereverb, DeEcho Normal/Aggressive/DeReverb). MDX-Net handles stereo reverbs best, DeEcho handles echo/delay and single-channel reverbs. For the cleanest result, run MDX-Net first then DeEcho-Aggressive."
                    )
                )
                with gr.Row():
                    with gr.Column():
                        dir_wav_input = gr.Textbox(
                            label=i18n("Input folder for separation"),
                            placeholder=MAC_PLACEHOLDERS["dir"],
                        )
                        wav_inputs = gr.File(
                            file_count="multiple",
                            label=i18n(
                                "Or upload multiple files (folder input preferred)"
                            ),
                        )
                    with gr.Column():
                        model_choose = gr.Dropdown(
                            label=i18n("UVR5 model"), choices=uvr5_names
                        )
                        agg = gr.Slider(
                            minimum=0,
                            maximum=20,
                            step=1,
                            label="Aggressiveness",
                            value=10,
                            interactive=True,
                            visible=False,  # Hidden until advanced tuning is supported
                        )
                        opt_vocal_root = gr.Textbox(
                            label=i18n("Output folder for vocals"), value="opt"
                        )
                        opt_ins_root = gr.Textbox(
                            label=i18n("Output folder for instrumentals"), value="opt"
                        )
                        format0 = gr.Radio(
                            label=i18n("Export format"),
                            choices=["wav", "flac", "mp3", "m4a"],
                            value="flac",
                            interactive=True,
                        )
                    but2 = gr.Button(i18n("Start separation"), variant="primary")
                    vc_output4 = gr.Textbox(label=i18n("Status / logs"))
                    but2.click(
                        uvr,
                        [
                            model_choose,
                            dir_wav_input,
                            opt_vocal_root,
                            wav_inputs,
                            opt_ins_root,
                            agg,
                            format0,
                        ],
                        [vc_output4],
                        api_name="uvr_convert",
                    )
        with gr.TabItem(i18n("Training")):
            gr.Markdown(
                value=i18n(
                    "Step 1: Configure your experiment. Training data lives under logs/<experiment>, one folder per experiment containing configs, logs, and resulting models."
                )
            )
            with gr.Row():
                exp_dir1 = gr.Textbox(label=i18n("Experiment name"), value="mi-test")
                sr2 = gr.Radio(
                    label=i18n("Target sample rate"),
                    choices=["40k", "48k"],
                    value="40k",
                    interactive=True,
                )
                if_f0_3 = gr.Radio(
                    label=i18n("Enable pitch guidance"),
                    choices=[True, False],
                    value=True,
                    interactive=True,
                )
                version19 = gr.Radio(
                    label=i18n("Model version"),
                    choices=["v1", "v2"],
                    value="v2",
                    interactive=True,
                    visible=True,
                )
                np7 = gr.Slider(
                    minimum=0,
                    maximum=config.n_cpu,
                    step=1,
                    label=i18n("CPU processes for preprocessing / F0 extraction"),
                    value=int(np.ceil(config.n_cpu / 1.5)),
                    interactive=True,
                )
            with gr.Group():
                gr.Markdown(
                    value=i18n(
                        "Step 2a: Automatically slice and normalize all audio files inside the training folder."
                    )
                )
                with gr.Row():
                    trainset_dir4 = gr.Textbox(
                        label=i18n("Training data folder"),
                        value="/Users/yourname/datasets/example_training_data",
                    )
                    spk_id5 = gr.Slider(
                        minimum=0,
                        maximum=4,
                        step=1,
                        label=i18n("Target speaker ID"),
                        value=0,
                        interactive=True,
                    )
                    but1 = gr.Button(i18n("Process data"), variant="primary")
                    info1 = gr.Textbox(label=i18n("Status / logs"), value="")
                    but1.click(
                        preprocess_dataset,
                        [trainset_dir4, exp_dir1, sr2, np7],
                        [info1],
                        api_name="train_preprocess",
                    )
            with gr.Group():
                gr.Markdown(
                    value=i18n(
                        "Step 2b: Extract F0 with CPU (if enabled) and acoustic features with GPU."
                    )
                )
                with gr.Row():
                    with gr.Column():
                        gpus6 = gr.Textbox(
                            label=i18n("GPU IDs for feature extraction (e.g. 0-1-2)"),
                            value=gpus,
                            interactive=True,
                            visible=F0GPUVisible,
                        )
                        gpu_info9 = gr.Textbox(
                            label=i18n("GPU info"), value=gpu_info, visible=F0GPUVisible
                        )
                    with gr.Column():
                        f0method8 = gr.Radio(
                            label=i18n(
                                "F0 extraction method (rmvpe_gpu recommended for highest quality)"
                            ),
                            choices=["pm", "harvest", "dio", "rmvpe", "rmvpe_gpu"],
                            value="rmvpe_gpu",
                            interactive=True,
                        )
                        gpus_rmvpe = gr.Textbox(
                            label=i18n(
                                "RMVPE GPU config (e.g. 0-0-1 runs two workers on GPU0 and one on GPU1)"
                            ),
                            value="%s-%s" % (gpus, gpus),
                            interactive=True,
                            visible=F0GPUVisible,
                        )
                    but2 = gr.Button(i18n("Extract features"), variant="primary")
                    info2 = gr.Textbox(
                        label=i18n("Status / logs"), value="", max_lines=8
                    )
                    f0method8.change(
                        fn=change_f0_method,
                        inputs=[f0method8],
                        outputs=[gpus_rmvpe],
                    )
                    but2.click(
                        extract_f0_feature,
                        [
                            gpus6,
                            np7,
                            f0method8,
                            if_f0_3,
                            exp_dir1,
                            version19,
                            gpus_rmvpe,
                        ],
                        [info2],
                        api_name="train_extract_f0_feature",
                    )
            with gr.Group():
                gr.Markdown(value=i18n("Step 3: Configure training settings"))
                with gr.Row():
                    save_epoch10 = gr.Slider(
                        minimum=1,
                        maximum=50,
                        step=1,
                        label=i18n("Checkpoint save frequency"),
                        value=5,
                        interactive=True,
                    )
                    total_epoch11 = gr.Slider(
                        minimum=2,
                        maximum=1000,
                        step=1,
                        label=i18n("Total epochs"),
                        value=20,
                        interactive=True,
                    )
                    batch_size12 = gr.Slider(
                        minimum=1,
                        maximum=40,
                        step=1,
                        label=i18n("Batch size per GPU"),
                        value=default_batch_size,
                        interactive=True,
                    )
                    if_save_latest13 = gr.Radio(
                        label=i18n("Only keep latest checkpoint"),
                        choices=[i18n("Yes"), i18n("No")],
                        value=i18n("No"),
                        interactive=True,
                    )
                    if_cache_gpu17 = gr.Radio(
                        label=i18n(
                            "Cache training set into GPU memory (only for very small datasets)"
                        ),
                        choices=[i18n("Yes"), i18n("No")],
                        value=i18n("No"),
                        interactive=True,
                    )
                    if_save_every_weights18 = gr.Radio(
                        label=i18n(
                            "Export compact weights to assets/weights every save interval"
                        ),
                        choices=[i18n("Yes"), i18n("No")],
                        value=i18n("No"),
                        interactive=True,
                    )
                with gr.Row():
                    pretrained_G14 = gr.Textbox(
                        label=i18n("Pretrained generator path"),
                        value="assets/pretrained_v2/f0G40k.pth",
                        interactive=True,
                    )
                    pretrained_D15 = gr.Textbox(
                        label=i18n("Pretrained discriminator path"),
                        value="assets/pretrained_v2/f0D40k.pth",
                        interactive=True,
                    )
                    sr2.change(
                        change_sr2,
                        [sr2, if_f0_3, version19],
                        [pretrained_G14, pretrained_D15],
                    )
                    version19.change(
                        change_version19,
                        [sr2, if_f0_3, version19],
                        [pretrained_G14, pretrained_D15, sr2],
                    )
                    if_f0_3.change(
                        change_f0,
                        [if_f0_3, sr2, version19],
                        [f0method8, gpus_rmvpe, pretrained_G14, pretrained_D15],
                    )
                    gpus16 = gr.Textbox(
                        label=i18n("GPU IDs for training (e.g. 0-1-2)"),
                        value=gpus,
                        interactive=True,
                    )
                    but3 = gr.Button(i18n("Train model"), variant="primary")
                    but4 = gr.Button(i18n("Train feature index"), variant="primary")
                    but5 = gr.Button(i18n("One-click training"), variant="primary")
                    info3 = gr.Textbox(
                        label=i18n("Status / logs"), value="", max_lines=10
                    )
                    but3.click(
                        click_train,
                        [
                            exp_dir1,
                            sr2,
                            if_f0_3,
                            spk_id5,
                            save_epoch10,
                            total_epoch11,
                            batch_size12,
                            if_save_latest13,
                            pretrained_G14,
                            pretrained_D15,
                            gpus16,
                            if_cache_gpu17,
                            if_save_every_weights18,
                            version19,
                        ],
                        info3,
                        api_name="train_start",
                    )
                    but4.click(train_index, [exp_dir1, version19], info3)
                    but5.click(
                        train1key,
                        [
                            exp_dir1,
                            sr2,
                            if_f0_3,
                            trainset_dir4,
                            spk_id5,
                            np7,
                            f0method8,
                            save_epoch10,
                            total_epoch11,
                            batch_size12,
                            if_save_latest13,
                            pretrained_G14,
                            pretrained_D15,
                            gpus16,
                            if_cache_gpu17,
                            if_save_every_weights18,
                            version19,
                            gpus_rmvpe,
                        ],
                        info3,
                        api_name="train_start_all",
                    )

        with gr.TabItem(i18n("Checkpoint Tools")):
            with gr.Group():
                gr.Markdown(value=i18n("Model blending for testing vocal tone mixes"))
                with gr.Row():
                    ckpt_a = gr.Textbox(
                        label=i18n("Model A path"), value="", interactive=True
                    )
                    ckpt_b = gr.Textbox(
                        label=i18n("Model B path"), value="", interactive=True
                    )
                    alpha_a = gr.Slider(
                        minimum=0,
                        maximum=1,
                        label=i18n("Model A blend weight"),
                        value=0.5,
                        interactive=True,
                    )
                with gr.Row():
                    sr_ = gr.Radio(
                        label=i18n("Target sample rate"),
                        choices=["40k", "48k"],
                        value="40k",
                        interactive=True,
                    )
                    if_f0_ = gr.Radio(
                        label=i18n("Pitch guidance"),
                        choices=[i18n("Yes"), i18n("No")],
                        value=i18n("Yes"),
                        interactive=True,
                    )
                    info__ = gr.Textbox(
                        label=i18n("Metadata to embed"),
                        value="",
                        max_lines=8,
                        interactive=True,
                    )
                    name_to_save0 = gr.Textbox(
                        label=i18n("Save name (without extension)"),
                        value="",
                        max_lines=1,
                        interactive=True,
                    )
                    version_2 = gr.Radio(
                        label=i18n("Model version"),
                        choices=["v1", "v2"],
                        value="v1",
                        interactive=True,
                    )
                with gr.Row():
                    but6 = gr.Button(i18n("Merge"), variant="primary")
                    info4 = gr.Textbox(
                        label=i18n("Status / logs"), value="", max_lines=8
                    )
                but6.click(
                    merge,
                    [
                        ckpt_a,
                        ckpt_b,
                        alpha_a,
                        sr_,
                        if_f0_,
                        info__,
                        name_to_save0,
                        version_2,
                    ],
                    info4,
                    api_name="ckpt_merge",
                )  # def merge(path1,path2,alpha1,sr,f0,info):
            with gr.Group():
                gr.Markdown(
                    value=i18n("Edit metadata (weights folder checkpoints only)")
                )
                with gr.Row():
                    ckpt_path0 = gr.Textbox(
                        label=i18n("Model path"), value="", interactive=True
                    )
                    info_ = gr.Textbox(
                        label=i18n("New metadata JSON"),
                        value="",
                        max_lines=8,
                        interactive=True,
                    )
                    name_to_save1 = gr.Textbox(
                        label=i18n("Save name (blank to overwrite)"),
                        value="",
                        max_lines=8,
                        interactive=True,
                    )
                with gr.Row():
                    but7 = gr.Button(i18n("Update info"), variant="primary")
                    info5 = gr.Textbox(
                        label=i18n("Status / logs"), value="", max_lines=8
                    )
                but7.click(
                    change_info,
                    [ckpt_path0, info_, name_to_save1],
                    info5,
                    api_name="ckpt_modify",
                )
            with gr.Group():
                gr.Markdown(
                    value=i18n(
                        "Inspect model metadata (weights folder checkpoints only)"
                    )
                )
                with gr.Row():
                    ckpt_path1 = gr.Textbox(
                        label=i18n("Model path"), value="", interactive=True
                    )
                    but8 = gr.Button(i18n("Inspect"), variant="primary")
                    info6 = gr.Textbox(
                        label=i18n("Status / logs"), value="", max_lines=8
                    )
                but8.click(show_info, [ckpt_path1], info6, api_name="ckpt_show")
            with gr.Group():
                gr.Markdown(
                    value=i18n(
                        "Extract a compact checkpoint from logs/<experiment> when training stops early or you want to inspect an intermediate generator."
                    )
                )
                with gr.Row():
                    ckpt_path2 = gr.Textbox(
                        label=i18n("Full checkpoint path"),
                        value="/Users/yourname/logs/experiment_f0_48k/G_23333.pth",
                        interactive=True,
                    )
                    save_name = gr.Textbox(
                        label=i18n("Save name"), value="", interactive=True
                    )
                    sr__ = gr.Radio(
                        label=i18n("Target sample rate"),
                        choices=["32k", "40k", "48k"],
                        value="40k",
                        interactive=True,
                    )
                    if_f0__ = gr.Radio(
                        label=i18n("Pitch guidance (1 yes, 0 no)"),
                        choices=["1", "0"],
                        value="1",
                        interactive=True,
                    )
                    version_1 = gr.Radio(
                        label=i18n("Model version"),
                        choices=["v1", "v2"],
                        value="v2",
                        interactive=True,
                    )
                    info___ = gr.Textbox(
                        label=i18n("Metadata to embed"),
                        value="",
                        max_lines=8,
                        interactive=True,
                    )
                    but9 = gr.Button(i18n("Extract"), variant="primary")
                    info7 = gr.Textbox(
                        label=i18n("Status / logs"), value="", max_lines=8
                    )
                    ckpt_path2.change(
                        change_info_, [ckpt_path2], [sr__, if_f0__, version_1]
                    )
                but9.click(
                    extract_small_model,
                    [ckpt_path2, save_name, sr__, if_f0__, info___, version_1],
                    info7,
                    api_name="ckpt_extract",
                )

        with gr.TabItem(i18n("ONNX Export")):
            with gr.Row():
                ckpt_dir = gr.Textbox(
                    label=i18n("RVC checkpoint path"), value="", interactive=True
                )
            with gr.Row():
                onnx_dir = gr.Textbox(
                    label=i18n("ONNX export path"), value="", interactive=True
                )
            with gr.Row():
                infoOnnx = gr.Label(label="info")
            with gr.Row():
                butOnnx = gr.Button(i18n("Export ONNX model"), variant="primary")
            butOnnx.click(
                export_onnx, [ckpt_dir, onnx_dir], infoOnnx, api_name="export_onnx"
            )

        tab_faq = i18n("FAQ")
        with gr.TabItem(tab_faq):
            try:
                if tab_faq == "FAQ":
                    with open("docs/cn/faq.md", "r", encoding="utf8") as f:
                        info = f.read()
                else:
                    with open("docs/en/faq_en.md", "r", encoding="utf8") as f:
                        info = f.read()
                gr.Markdown(value=info)
            except:
                gr.Markdown(traceback.format_exc())

    if config.iscolab:
        app.queue(max_size=1022).launch(share=True)
    else:
        app.queue(max_size=1022).launch(
            server_name="0.0.0.0",
            inbrowser=not config.noautoopen,
            server_port=config.listen_port,
            quiet=True,
        )
