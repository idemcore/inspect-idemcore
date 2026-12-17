import importlib.util
from pathlib import Path

from inspect_ai import eval


def test_example_task_runs_offline_with_mockllm(tmp_path):
    path = Path(__file__).parent.parent / "examples" / "arithmetic.py"
    spec = importlib.util.spec_from_file_location("arithmetic_example", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    log = eval(mod.arithmetic(), model="mockllm/model", log_dir=str(tmp_path), display="none")[0]
    assert log.status == "success" and len(log.samples) == 3
