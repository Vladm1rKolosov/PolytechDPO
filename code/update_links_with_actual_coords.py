import orjson
import pandas as pd
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count


def generate_annotation(nodes_path: str, links_path: str):

    with open(links_path, "rb") as file:
        result_data = orjson.loads(file.read())

    with open(nodes_path, "rb") as file:
        coords_data = orjson.loads(file.read())

    for node in result_data["nodes"]:
        node_id = node["id"]
        if node_id in coords_data:
            coords = coords_data[node_id]
            node["pos"] = [
                (coords["x0"] + coords["y0"]) / 2,
                (coords["x1"] + coords["y1"]) / 2,
            ]

    return result_data


def generate_new_jsons(nodes_path, links_path, annotations_path, max_workers=None):

    all_links = list(Path(links_path).rglob("image_link_*.json"))
    links = list(map(str, all_links))

    all_nodes = list(Path(nodes_path).rglob("image_*.json"))
    nodes = list(map(str, all_nodes))

    pairs = []
    for node_file in nodes:

        import re

        numbers = re.findall(r"\d+", node_file)
        if numbers:
            image_num = numbers[-1]
            link_file = str(Path(links_path) / f"image_link_{image_num}.json")
            if link_file in links:
                pairs.append((node_file, link_file))

    if max_workers is None:
        max_workers = cpu_count()

    results = []
    with Pool(processes=max_workers) as pool:
        processed = pool.starmap(generate_annotation, pairs)

        for i, (node_file, link_file) in enumerate(pairs):
            import re

            numbers = re.findall(r"\d+", node_file)
            image_num = numbers[-1] if numbers else str(i)

            output_file = Path(annotations_path) / f"annotation_{image_num}.json"
            with open(output_file, "wb") as f:
                f.write(orjson.dumps(processed[i]))

            results.append(processed[i]) 
            print(f"Сохранено: {output_file}")

    return results


if __name__ == "__main__":
    nodes_path = "E:/Python/RD_1/data/actual_data/nodes"
    links_path = "E:/Python/RD_1/data/actual_data/links"
    annotations_path = "E:/Python/RD_1/data/actual_data/annotations"

    generate_new_jsons(nodes_path, links_path, annotations_path)
