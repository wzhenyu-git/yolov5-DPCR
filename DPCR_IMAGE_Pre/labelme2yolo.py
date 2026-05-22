import json
import os
import glob


# ================= 配置区 =================
# 1. 你的类别映射表 (必须按顺序从 0 开始)
CLASSES = ["0", "1"]

# 2. 文件夹路径
JSON_DIR = r"H:\DEEPLEARN\20260513-remap\YOLO_TEST_DATASHEET\CY7\json"  # LabelMe JSON 文件所在目录
SAVE_DIR = r"H:\DEEPLEARN\20260513-remap\YOLO_TEST_DATASHEET\CY7\yolo_txt"  # yolotext


# ==========================================

def convert(size, box):
    """归一化坐标: (xmin, xmax, ymin, ymax) -> (x, y, w, h)"""
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)


def decode_json(json_file):
    txt_name = os.path.basename(json_file).replace(".json", ".txt")
    txt_path = os.path.join(SAVE_DIR, txt_name)

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    img_w = data['imageWidth']
    img_h = data['imageHeight']

    with open(txt_path, 'w') as f_out:
        for shape in data['shapes']:
            label = shape['label']
            if label not in CLASSES:
                print(f"警告: 类别 '{label}' 不在 CLASSES 列表中，已跳过。")
                continue

            class_id = CLASSES.index(label)
            points = shape['points']

            # 处理多边形或矩形：获取其最小外接矩形的边界
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]

            xmin, xmax = min(x_coords), max(x_coords)
            ymin, ymax = min(y_coords), max(y_coords)

            # 转换为 YOLO 格式坐标
            bb = convert((img_w, img_h), (xmin, xmax, ymin, ymax))
            f_out.write(f"{class_id} {' '.join([f'{a:.6f}' for a in bb])}\n")


if __name__ == "__main__":
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)

    json_files = glob.glob(os.path.join(JSON_DIR, "*.json"))
    print(f"开始转换，共找到 {len(json_files)} 个文件...")

    for file in json_files:
        decode_json(file)

    print("转换完成！TXT 文件已保存至:", SAVE_DIR)