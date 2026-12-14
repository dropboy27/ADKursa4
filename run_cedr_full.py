"""Одна сессия CEDR. --minutes задаёт её длительность."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

parser = argparse.ArgumentParser(description="Локальная генерация текстов CEDR")
duration = parser.add_mutually_exclusive_group()
duration.add_argument("--minutes", type=float, help="Остановить сессию по времени или при выполнении общей цели")
duration.add_argument("--until-stopped", action="store_true", help="Работать до общей цели или ручной остановки")
parser.add_argument("--accepted", type=int, help="Максимум новых принятых текстов за сессию")
parser.add_argument("--export-only", action="store_true", help="Обновить таблицы без генерации")
args = parser.parse_args()
if args.minutes is not None and (not math.isfinite(args.minutes) or args.minutes <= 0):
    parser.error("--minutes должно быть положительным числом")
if args.accepted is not None and args.accepted <= 0:
    parser.error("--accepted должно быть положительным целым числом")

path = Path(__file__).with_name("synt_cedr.ipynb")
os.chdir(path.parent)
lock_file = open(".cedr_synthesis.lock", "w")
try:
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("Уже выполняется другая сессия CEDR.")
notebook = json.loads(path.read_text(encoding="utf-8"))
shell = InteractiveShell.instance()
shell.execution_count = max(cell.get("execution_count") or 0 for cell in notebook["cells"]) + 1
shared = {"single-paraphrase-settings", "paraphrase-request-function", "paraphrase-attempt-function", "excel-format-function"}

for index, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code" or index == 0:
        continue
    name = cell["id"]
    if not (index < 24 or name in shared or name.startswith("full-")):
        continue
    if name == "full-run" and args.export_only:
        continue
    count = shell.execution_count
    if name == "full-run":
        result = shell.run_cell("".join(cell["source"]), store_history=True)
        outputs = [{"output_type": "stream", "name": "stdout",
                    "text": [f"Автоматически принято: {len(shell.user_ns['accepted'])}\n"]}]
    else:
        with capture_output() as captured:
            result = shell.run_cell("".join(cell["source"]), store_history=index >= 24)
        outputs = []
        for label, value in [("stdout", captured.stdout), ("stderr", captured.stderr)]:
            if value:
                outputs.append({"output_type": "stream", "name": label, "text": value.splitlines(keepends=True)})
        for output in captured.outputs:
            outputs.append({"output_type": "display_data", "data": output.data, "metadata": output.metadata})
        print(name, captured.stdout.strip(), flush=True)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(f"Ошибка в {name}: {result.error_before_exec or result.error_in_exec}")
    if name == "full-settings" and (args.minutes is not None or args.until_stopped):
        minutes = math.inf if args.until_stopped else args.minutes
        shell.user_ns.update(MAX_RUN_MINUTES=minutes, MAX_NEW_ACCEPTED=shell.user_ns["TOTAL_TARGET"],
                             MAX_CHECKED_PER_RUN=float("inf"))
    if name == "full-settings" and args.accepted is not None:
        shell.user_ns["MAX_NEW_ACCEPTED"] = args.accepted
    if index >= 24:
        cell.update(execution_count=count, outputs=outputs)
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
