from pathlib import Path
from functools import partial
from multiprocessing import Pool, cpu_count
import cv2
import pandas as pd
import orjson
import math
import re
import numpy as np
import random


OUTPUT_PATH = "E:/Python/RD_1/data/crop_dataset"
IMAGES_PATH = "E:/Python/RD_1/data/actual_data/images"
ANNOTATIONS_PATH = "E:/Python/RD_1/data/actual_data/annotations"


def process_annotation(file_path):

    file_index = file_path[file_path.rfind("_") + 1 : file_path.rfind(".")]

    try:
        with open(file_path, "rb") as file:
            data = orjson.loads(file.read())

        df_nodes = pd.DataFrame(data.get("nodes", []))
        if df_nodes.empty:
            return

        df_nodes["image_id"] = int(file_index)
        df_nodes["x"] = df_nodes["pos"].apply(lambda p: p[0])
        df_nodes["y"] = df_nodes["pos"].apply(lambda p: p[1])

        df_nodes = df_nodes[
            ["image_id", "id", "label", "node_size", "node_sahpe", "x", "y"]
        ].rename(
            columns={
                "id": "node_label",
                "label": "node_type",
                "node_sahpe": "node_shape",
            }
        )

        df_links = pd.DataFrame(data.get("links", []))
        if not df_links.empty:
            df_links["image_id"] = int(file_index)
            df_links = df_links[["image_id", "source", "target"]].rename(
                columns={"source": "source_node", "target": "target_node"}
            )

        return ("link", (df_nodes, df_links))

    except Exception as e:
        print(f"{file_path} - {e}")
        return


def process_all_annotations(files_path, max_workers=None):

    all_files = list(Path(files_path).rglob("annotation_*.json"))
    files = list(map(str, all_files))

    if max_workers is None:
        max_workers = max(1, cpu_count() - 1)

    nodes_list = []
    links_list = []

    with Pool(processes=max_workers) as pool:
        results = pool.imap_unordered(process_annotation, files)

        completed = 0
        for result in results:
            completed += 1

            if completed % 1000 == 0:
                print(f"Обработано {completed}/{len(files)} json")

            if result:
                result_type, data = result

                if result_type == "link":
                    df_nodes, df_links = data
                    if not df_nodes.empty:
                        nodes_list.append(df_nodes)
                    if not df_links.empty:
                        links_list.append(df_links)

    df_nodes = (
        pd.concat(nodes_list, ignore_index=True) if nodes_list else pd.DataFrame()
    )
    df_links = (
        pd.concat(links_list, ignore_index=True) if links_list else pd.DataFrame()
    )

    return df_nodes, df_links


def generation_pairs_for_image(nodes, links):

    pairs = []

    links = links.merge(
        nodes,
        left_on=["image_id", "source_node"],
        right_on=["image_id", "node_label"],
    )
    links = links.rename(columns={"x": "source_x", "y": "source_y"})
    links = links[["image_id", "source_node", "target_node", "source_x", "source_y"]]

    links = links.merge(
        nodes,
        left_on=["image_id", "target_node"],
        right_on=["image_id", "node_label"],
    )
    links = links.rename(columns={"x": "target_x", "y": "target_y"})
    links = links[
        [
            "image_id",
            "source_node",
            "target_node",
            "source_x",
            "source_y",
            "target_x",
            "target_y",
        ]
    ]

    for _, row in links.iterrows():
        pair = {
            "source": (row["source_x"], row["source_y"]),
            "source node": row["source_node"].split("_")[0],
            "target": (row["target_x"], row["target_y"]),
            "target_node": row["target_node"].split("_")[0],
            "label": 1,
        }
        pairs.append(pair)

    for i in range(len(nodes["node_label"])):
        for j in range(i + 1, len(nodes["node_label"])):
            df_source = nodes.iloc[i, 5], nodes.iloc[i, 6]
            df_target = nodes.iloc[j, 5], nodes.iloc[j, 6]
            forward_link = {
                "source": (df_source[0], df_source[1]),
                "source node": nodes.iloc[i, 2],
                "target": (df_target[0], df_target[1]),
                "target_node": nodes.iloc[j, 2],
                "label": 1,
            }
            backward_link = {
                "source": (df_target[0], df_target[1]),
                "source node": nodes.iloc[j, 2],
                "target": (df_source[0], df_source[1]),
                "target_node": nodes.iloc[i, 2],
                "label": 1,
            }

            if forward_link not in pairs and backward_link not in pairs:
                forward_link["label"] = 0
                pairs.append(forward_link)

    return pairs


def crop_image(image_path, image_pairs, output_path, image_size=(320, 32)):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Ошибка - {image_path}")
        return

    pairs = image_pairs
    image_idx = int(re.findall(r"\d+", image_path)[-1])
    new_pairs = []

    for crop_idx, pair in enumerate(pairs):
        source = pair["source"]
        source_node = pair["source node"]
        target = pair["target"]
        target_node = pair["target_node"]
        label = pair["label"]

        h, w = image.shape[:2]

        padding = 400
        padded_image = cv2.copyMakeBorder(
            image,
            padding,
            padding,
            padding,
            padding,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )

        source = (source[0] + padding, source[1] + padding)
        target = (target[0] + padding, target[1] + padding)

        h, w = padded_image.shape[:2]

        center_x = (source[0] + target[0]) / 2
        center_y = (source[1] + target[1]) / 2
        angle = math.degrees(math.atan2(target[1] - source[1], target[0] - source[0]))

        length = math.hypot(source[0] - target[0], source[1] - target[1])
        crop_w = max(50, int(length + 100))
        crop_h = 25

        M = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)

        rotated = cv2.warpAffine(
            padded_image,
            M,
            (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        src_point = np.array([source[0], source[1], 1])
        tgt_point = np.array([target[0], target[1], 1])

        new_source = M @ src_point
        new_target = M @ tgt_point

        new_center_x = int((new_source[0] + new_target[0]) / 2)
        new_center_y = int((new_source[1] + new_target[1]) / 2)

        x1 = new_center_x - crop_w // 2
        x2 = new_center_x + crop_w // 2
        y1 = new_center_y - crop_h // 2
        y2 = new_center_y + crop_h // 2

        x1 = int(max(0, x1))
        x2 = int(min(w, x2))
        y1 = int(max(0, y1))
        y2 = int(min(h, y2))

        if x1 >= x2 or y1 >= y2:
            print(
                f"Некорректные координаты - image_{image_idx}_crop_{crop_idx + 1}.jpg"
            )
            continue

        try:
            crop = rotated[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            crop_source = (new_source[0] - x1, new_source[1] - y1)
            crop_target = (new_target[0] - x1, new_target[1] - y1)

            if image_size and crop.size > 0:
                orig_crop_h, orig_crop_w = crop.shape[:2]
                target_w, target_h = image_size

                if orig_crop_w == 0 or orig_crop_h == 0:
                    print(f"Нулевая размерность image_{image_idx}_crop_{crop_idx + 1}")
                    continue

                crop = cv2.resize(crop, image_size)

                new_source = (
                    float(crop_source[0] * target_w / orig_crop_w),
                    float(crop_source[1] * target_h / orig_crop_h),
                )
                new_target = (
                    float(crop_target[0] * target_w / orig_crop_w),
                    float(crop_target[1] * target_h / orig_crop_h),
                )

            cv2.imwrite(
                f"{output_path}/images/image_{image_idx}_crop_{crop_idx + 1}.jpg", crop
            )

            json_data = orjson.dumps(
                {
                    "source": new_source,
                    "source_node": source_node,
                    "target": new_target,
                    "target_node": target_node,
                    "label": label,
                }
            )
            with open(
                f"{output_path}/annotations/image_{image_idx}_crop_{crop_idx + 1}.json",
                "wb",
            ) as f:
                f.write(json_data)

            new_pairs.append(
                {
                    "source": new_source,
                    "source_node": source_node,
                    "target": new_target,
                    "target_node": target_node,
                    "label": label,
                }
            )

        except Exception as e:
            print(f"Ошибка - image_{image_idx}_crop_{crop_idx + 1}.jpg: {e}")
            continue

    return new_pairs


def sample_pairs(pairs, pos_ratio=0.4, random_state=42):
    if not pairs:
        return pairs

    random.seed(random_state)

    positives = [p for p in pairs if p["label"] == 1]
    negatives = [p for p in pairs if p["label"] == 0]

    n_pos = len(positives)
    if n_pos == 0:
        return []

    target_neg_count = int(n_pos * (1 - pos_ratio) / pos_ratio)

    sampled_negatives = random.sample(negatives, min(len(negatives), target_neg_count))

    balanced = positives + sampled_negatives
    random.shuffle(balanced)

    return balanced


def process_single_image(
    image_path, nodes_df, links_df, output_path, image_size=(320, 32)
):
    try:
        image_idx = int(re.findall(r"\d+", image_path)[-1])

        image_nodes = nodes_df[nodes_df["image_id"] == image_idx]
        image_links = links_df[links_df["image_id"] == image_idx]

        pairs = generation_pairs_for_image(image_nodes, image_links)
        pairs = sample_pairs(pairs, pos_ratio=0.4, random_state=42)
        crop_image(image_path, pairs, output_path, image_size)

        return {"image_idx": image_idx, "status": "success", "pairs_count": len(pairs)}

    except Exception as e:
        print(f"Ошибка - {image_path}: {e}")
        return {"image_idx": image_idx, "error": str(e)}


def generation_dataset(
    annotations_path, images_path, output_path, max_workers=None, image_size=(320, 32)
):

    nodes_df, links_df = process_all_annotations(annotations_path)
    images = list(map(str, Path(images_path).rglob("image_*.png")))

    if max_workers is None:
        max_workers = cpu_count() - 1

    process_func = partial(
        process_single_image,
        nodes_df=nodes_df,
        links_df=links_df,
        output_path=output_path,
        image_size=image_size,
    )

    results = []
    with Pool(processes=max_workers) as pool:
        for result in pool.imap_unordered(process_func, images):
            if result:
                results.append(result)
                if len(results) % 100 == 0:
                    print(f"Обработано {len(results)}/{len(images)} png")
    return results


if __name__ == "__main__":
    generation_dataset(ANNOTATIONS_PATH, IMAGES_PATH, OUTPUT_PATH)


