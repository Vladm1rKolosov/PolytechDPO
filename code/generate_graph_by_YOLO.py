from ultralytics import YOLO
from pathlib import Path
import torch
import numpy as np
import cv2
import networkx as nx
import matplotlib.pyplot as plt
import math
from model import PointEdgeClassifier
import orjson
from torchvision import transforms


def graph_visualize(graph: nx.DiGraph, image, figsize=(12, 8)) -> None:

    pos = nx.get_node_attributes(graph, "pos")
    plt.figure(figsize=figsize)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image)
    nx.draw(
        graph,
        with_labels=True,
        pos=pos,
        linewidths=6,
        node_size=150,
        font_size=10,
        alpha=0.8,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=15,
    )
    plt.gca()
    plt.show()
    return


def get_graph_by_YOLO(nodes_list, edges_list, image, show_graph=True) -> nx.Graph:

    graph = nx.DiGraph()

    for idx, node_coords in enumerate(nodes_list):
        x, y = node_coords
        graph.add_node(idx, pos=(x, y), x=x, y=y)

    for edge in edges_list:
        source_coords = edge["source"]
        target_coords = edge["target"]

        source_id = None
        target_id = None

        for node_id, node_data in graph.nodes(data=True):
            if (
                node_data["x"] == source_coords[0]
                and node_data["y"] == source_coords[1]
            ):
                source_id = node_id
            if (
                node_data["x"] == target_coords[0]
                and node_data["y"] == target_coords[1]
            ):
                target_id = node_id

        if source_id is not None and target_id is not None:
            graph.add_edge(source_id, target_id)

    if show_graph:
        graph_visualize(graph, image)

    return graph


def get_YOLO_result(image, YOLO_path: str):

    model = YOLO(Path(YOLO_path))
    results = model(image)

    boxes_list = []
    classes_list = []

    for result in results:

        boxes = result.boxes.xywh.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        for box, cls in zip(boxes, classes):
            boxes_list.append((float(box[0]), float(box[1])))
            classes_list.append(int(cls))

    return boxes_list, classes_list


def generate_pairs_for_CNN(boxes_list, classes_list):
    pairs = []

    for i in range(len(boxes_list)):
        for j in range(len(boxes_list)):
            if i == j:
                continue

            source = boxes_list[i]
            target = boxes_list[j]

            # source_class = classes_list[i]
            # target_class = classes_list[j]

            # names: {0: 'Joint', 1: 'Separator', 2: 'Well'}

            # if target_class == 1:
            #     continue

            # if target_class == 2:
            #     continue

            link = {
                "source": (float(source[0]), float(source[1])),
                "target": (float(target[0]), float(target[1])),
                # "source_class": source_class,
                # "target_class": target_class,
            }

            pairs.append(link)

    return pairs


def get_CNN_result(CNN_path, pairs, image, output_path, image_size=(320, 32)):

    model = PointEdgeClassifier()
    model.load_state_dict(torch.load(CNN_path))
    model.eval()

    new_pairs = []
    for idx, pair in enumerate(pairs):
        source = pair["source"]
        target = pair["target"]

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

        crop = rotated[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        crop_source = (new_source[0] - x1, new_source[1] - y1)
        crop_target = (new_target[0] - x1, new_target[1] - y1)

        if image_size and crop.size > 0:
            orig_crop_h, orig_crop_w = crop.shape[:2]
            target_w, target_h = image_size

            crop = cv2.resize(crop, image_size)

            new_source = (
                float(crop_source[0] * target_w / orig_crop_w),
                float(crop_source[1] * target_h / orig_crop_h),
            )
            new_target = (
                float(crop_target[0] * target_w / orig_crop_w),
                float(crop_target[1] * target_h / orig_crop_h),
            )

        transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )
        new_image = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        new_image = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
        new_image = transform(new_image)
        new_image = new_image.unsqueeze(0)

        source_tensor = torch.tensor(new_source, dtype=torch.float32)
        target_tensor = torch.tensor(new_target, dtype=torch.float32)

        source_tensor = source_tensor.unsqueeze(0)
        target_tensor = target_tensor.unsqueeze(0)

        # print(new_source, new_target)

        with torch.no_grad():
            output = model(new_image, target_tensor, source_tensor)

        # cv2.imwrite(f"{output_path}/images/image_{idx}.jpg", crop)

        json_data = orjson.dumps(
            {
                "source": new_source,
                "target": new_target,
                "label": round(torch.sigmoid(output)[0][0].item(), 4),
            }
        )

        with open(
            f"{output_path}/annotations/image_{idx}.json",
            "wb",
        ) as f:
            f.write(json_data)

        if (torch.sigmoid(output) > 0.5).int() == 1:
            new_pairs.append(
                {
                    "source": pair["source"],
                    "target": pair["target"],
                    "assurance": round(torch.sigmoid(output)[0][0].item(), 4),
                }
            )
            # new_pairs.append(torch.sigmoid(output))

    return new_pairs


if __name__ == "__main__":
    image = cv2.imread("E:/Python/RD_1/data/actual_data/images/image_2.png")
    YOLO_path = "E:/Python/RD_1/model/YOLO_best.pt"
    CNN_path = "E:/Python/RD_1/model/V6/best_model.pth"
    output = "E:/Python/RD_1/data/handmade_data"

    data = get_YOLO_result(image, YOLO_path)
    nodes = data[0]
    classes = data[1]
    all_links = generate_pairs_for_CNN(nodes, classes)

    print(data)

    print(len(all_links))

    # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    links = get_CNN_result(CNN_path, all_links, image, output)

    print(links, len(links))

    get_graph_by_YOLO(nodes, links, image)

    # model = PointEdgeClassifier()
    # model.load_state_dict(torch.load(CNN_path))
    # model.eval()
    # print(model())
