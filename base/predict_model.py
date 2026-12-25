from consts.app_paths import resolve_data_path
import json

from base.load_audio import get_audio_files_and_labels
from base.load_config import load_config
from base.model_config import init_model_from_config, preprocess_raw_signals
from base.onnx_audio import OnnxAudioPredictor, SAMPLE_RATE, is_onnx
from consts import error_code, model_consts


def predict(predict_dir,
            load_model_path=None,
            model=None,
            **kwargs):
    ret_code, ret = get_audio_files_and_labels(predict_dir, sr=SAMPLE_RATE if is_onnx(load_model_path) else None)
    if ret_code != error_code.OK:
        return json.dumps({"ret_code": ret_code,
                           "ret_msg": ret,
                           "result": [[ret]]})
    signals, file_names, fs, _ = ret
    ret_str, _ = predict_from_audio(signals, file_names, fs, load_model_path=load_model_path, model=model, **kwargs)

    return ret_str


def predict_from_audio(signals,
                       file_names,
                       fs,
                       load_model_path=None,
                       model=None,
                       **kwargs):
    if is_onnx(load_model_path):
        model = OnnxAudioPredictor(load_model_path, kwargs.get("config_path"))
        y_pred, pred_score = model.predict(signals, fs)
        pred_config = {"acc_req": model.threshold}
    else:
        config_path = kwargs.get("config_path", resolve_data_path(model_consts.CONFIG_PATH, model_consts.DEFAULT_DIR))
        preprocess_config = load_config(config_path=config_path, module_name="preprocess")
        x_test = preprocess_raw_signals(signals, fs, preprocess_config)
        if load_model_path:
            model = init_model_from_config(**kwargs)
            model.load_model(load_model_path)
        if not model:
            return json.dumps({"ret_code": error_code.MISSING_MODEL,
                               "ret_msg": "missing model",
                               "result": [["missing model"]]}), {}
        y_pred, pred_score = model.predict(x_test, acc_req=None, verbose=0)
        pred_config = model.pred_config
    result = [[name, "OK" if label else "NG", str(score)]
              for name, label, score in zip(file_names, y_pred, pred_score, strict=True)]
    ret_str = json.dumps({"ret_code": error_code.OK,
                          "ret_msg": "finish predicting",
                          "result": result})
    return ret_str, pred_config
