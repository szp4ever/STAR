"""Register GNNLLaVAEval in VLMEvalKit config.py"""
import os

p = os.path.join(
    os.path.dirname(__file__), "..",
    "third_party", "VLMEvalKit", "vlmeval", "config.py"
)
p = os.path.normpath(p)
content = open(p, encoding="utf-8").read()

if "GNNLLaVAEval" in content:
    print("already registered in config.py")
else:
    insert = '    "GNNLLaVA": partial(vlm.GNNLLaVAEval, model_path="models/llava-1.5-7b-hf"),\n'
    # insert before the last closing brace of the supported_models dict
    idx = content.rfind("}")
    content = content[:idx] + insert + content[idx:]
    open(p, "w", encoding="utf-8").write(content)
    print("registered GNNLLaVA in config.py")
