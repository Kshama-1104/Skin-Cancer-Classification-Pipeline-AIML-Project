# Troubleshooting

This guide documents real issues observed in repository logs and audit checks, along with verified fixes.

---

## 1. `"OrderedDict object is not callable"` in `server.py`
- **Cause:** `MODEL_PATH` points to a PyTorch `state_dict` (`OrderedDict`) instead of a TorchScript `.pt` archive or full `nn.Module`.
- **Fix:** Export the `state_dict` using [export_to_torchscript.py](../../skin%20cancer%20deploy%20web%20page/export_to_torchscript.py) first, then pass `MODEL_PATH=model_scripted.pt` to `server.py`.

## 2. Exporting `VIT/vit-87.88%/final_vit_pytorch.pt` Fails With `--preset mobilenet_v3_large`
- **Cause:** Despite its filename and `VIT/` directory location, `final_vit_pytorch.pt` is a `torchvision.models.mobilenet_v3_large` `state_dict` with a custom `256`-unit hidden classifier layer (`classifier.0` and `classifier.3`), not `vit_b_16` or standard `--preset mobilenet_v3_large`.
- **Fix:** Pass `--preset mobilenet_v3_large_256` to [export_to_torchscript.py](../../skin%20cancer%20deploy%20web%20page/export_to_torchscript.py), which constructs the matching head from [VIT/vit-87.88%/vit.ipynb](../../VIT/vit-87.88%25/vit.ipynb).

## 3. `Could not deserialize class 'Functional'` When Loading `.keras` Models
- **Observed in:** [prediction_result.txt](../../skin%20cancer%20checker/prediction_result.txt) and [result.txt](../../skin%20cancer%20checker/result.txt).
- **Cause:** `.keras` checkpoints saved in Colab with Keras 3 (`keras.src.models.functional`) cannot be loaded by older TensorFlow 2.10 installations.
- **Fix:** Upgrade to TensorFlow 2.16+ / Keras 3 (`pip install --upgrade tensorflow`) before running `working_real_predictor.py` or `cancer_checker_11keras.py`.

## 4. `UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f52c'` on Windows
- **Observed in:** [output.txt](../../skin%20cancer%20checker/output.txt).
- **Cause:** Redirecting emoji `print()` output on Windows PowerShell defaults to `cp1252`.
- **Fix:** Run with UTF-8 encoding enabled: `$env:PYTHONIOENCODING = "utf-8"`.

## 5. Legacy `split_dataset.py` Behavior Without Arguments
- **Details:** Running [split_dataset.py](../../skin%20cancer%20metaheriquest/d1/split_dataset.py) with zero CLI arguments defaults to interactive splitting of `a1` (`80/20`).
- **Fix:** Pass explicit flags (`--source-dir`, `--output-dir`, `--train-ratio`, `--val-ratio`, `--test-ratio`, `--yes`); run `python "skin cancer metaheriquest/d1/split_dataset.py" --help` for full options.

## 6. `ModuleNotFoundError: No module named 'torchvision'`
- **Cause:** Running `export_to_torchscript.py` or `server.py` in a global Python environment without activating the project `.venv`.
- **Fix:** Activate `.venv` and run `pip install -r "skin cancer deploy web page/requirements.txt"`.
