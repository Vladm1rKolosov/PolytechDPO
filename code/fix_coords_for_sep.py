from pathlib import Path
from multiprocessing import Pool, cpu_count
from concurrent.futures import ThreadPoolExecutor
import orjson

ANNOTATIONS_PATH = "E:/Python/RD_1/data/actual_data/annotations"


def fix_sep_links(json_path, output_path=None):
    try:
        with open(json_path, "rb") as f:
            data = orjson.loads(f.read())

        changed = False
        for link in data.get("links", []):
            source, target = link.get("source", ""), link.get("target", "")
            if "sep" in str(source).lower() and "sep" not in str(target).lower():
                link["source"], link["target"] = target, source
                changed = True

        if changed:
            save_path = output_path or json_path
            with open(save_path, "wb") as f:
                f.write(orjson.dumps(data, option=orjson.OPT_INDENT_2))
        return changed
    except:
        return False


def fix_all_sep_links(input_dir, output_dir=None, workers=None):
    files = list(Path(input_dir).rglob("annotation_*.json"))
    if not files:
        print(f"Нет JSON файлов в {input_dir}")
        return

    workers = cpu_count() - 1

    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    def process(f):
        out = Path(output_dir) / f.relative_to(input_dir) if output_dir else None
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
        return fix_sep_links(f, out)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(process, files))

    success = sum(results)
    print(f"{success}/{len(files)}")


if __name__ == "__main__":
    fix_all_sep_links(ANNOTATIONS_PATH, ANNOTATIONS_PATH)
