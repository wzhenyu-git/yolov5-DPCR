import os
from pathlib import Path


def rename_dataset(img_dir, label_dir, prefix="data_"):
    # 转换为 Path 对象
    img_path = Path(img_dir)
    label_path = Path(label_dir)

    # 支持的图片格式
    img_formats = ('.jpg', '.jpeg', '.png', '.bmp')

    # 获取图片列表并排序，保证重命名的顺序性
    images = sorted([f for f in img_path.iterdir() if f.suffix.lower() in img_formats])

    count = 0
    for old_img_file in images:
        # 获取文件名（不带后缀），例如 'img_001'
        file_stem = old_img_file.stem

        # 构造对应的标签文件路径
        old_label_file = label_path / f"{file_stem}.txt"

        # 只有当图片和标签成对存在时才重命名（可选，也可以只重命名图片）
        if old_label_file.exists():
            # 生成新文件名，例如 'data_00001'
            new_name = f"{prefix}{count:05d}"

            # 1. 重命名图片
            new_img_file = img_path / f"{new_name}{old_img_file.suffix}"
            old_img_file.rename(new_img_file)

            # 2. 重命名标签
            new_label_file = label_path / f"{new_name}.txt"
            old_label_file.rename(new_label_file)

            print(f"成功: {file_stem} -> {new_name}")
            count += 1
        else:
            print(f"跳过: 未找到 {old_img_file.name} 对应的标签文件")

    print(f"\n任务完成！共重命名 {count} 对文件。")


# --- 使用设置 ---
train_images = r"H:\DEEPLEARN\20260513-remap\YOLO_VAL_DATASHEET\ORIGIN\HEX\image"  # 图片文件夹路径
train_labels = r"H:\DEEPLEARN\20260513-remap\YOLO_VAL_DATASHEET\ORIGIN\HEX\yolo_txt"  # 标签文件夹路径

# 执行
rename_dataset(train_images, train_labels, prefix="D_2")