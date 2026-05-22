from PIL import Image
import os

base_dir = r"H:\DEEPLEARN\20260513-remap\YOLO_VAL"

chanel = '/HEX'

#page = '/1/'
page = ''

source_dir_name = '/LED/'
flu_sample_dir_name = '/flou/'


result_base_name = r"H:\DEEPLEARN\20260513-remap\YOLO_VAL_SPLIT"



# 打开图像
#image = Image.open('your_image.jpg')

for root, dirs, files in os.walk(base_dir+chanel+page+source_dir_name):
    for file in files:
        source_file_name = os.path.join(root, file)
        print(source_file_name)
        print(os.path.splitext(file)[0])
        image = Image.open(source_file_name)
        for j in range(4):
            for i in range(4):
                box = (612 * i, 512 * j, 612 * (i + 1), 512 * (j + 1))
                slice = image.crop(box)
                slice.save(result_base_name+chanel+page+source_dir_name+os.path.splitext(file)[0]+'-{}-{}.jpg'.format(j,i))


for root, dirs, files in os.walk(base_dir+chanel+page+flu_sample_dir_name):
    for file in files:
        source_file_name = os.path.join(root, file)
        print(source_file_name)
        print(os.path.splitext(file)[0])
        image = Image.open(source_file_name)
        for j in range(4):
            for i in range(4):
                box = (612 * i, 512 * j, 612 * (i + 1), 512 * (j + 1))
                slice = image.crop(box)
                slice.save(result_base_name+chanel+page+flu_sample_dir_name+os.path.splitext(file)[0]+'-{}-{}.jpg'.format(j,i))