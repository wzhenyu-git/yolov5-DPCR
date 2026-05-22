import cv2
import json
import os
import time
def detect_droplets(source_file_name,flu_file_name, detect_file_name,detect_flu_file_name):
    print("Start detecting")
    loc_array = []

    if not os.path.exists(source_file_name):
        print("Droplet detection image does not exist, cannot detect.")
        return loc_array
    if not os.path.exists(flu_file_name):
        print("Fluorescence image does not exist, cannot detect.")
        return loc_array

    image = cv2.imread(source_file_name)

    flu_color_img = cv2.imread(flu_file_name)

    flu_image = cv2.imread(flu_file_name, cv2.IMREAD_GRAYSCALE)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    blur = cv2.GaussianBlur(gray, (3, 3), 1)

    blur = cv2.erode(blur, kernel, iterations=1)

    blur = cv2.medianBlur(blur, 3)

    detect_img = cv2.bilateralFilter(blur, -1, 12, 4)

    circles = cv2.HoughCircles(detect_img, cv2.HOUGH_GRADIENT, 1, 54,
                               param1=10, param2=15, minRadius=20, maxRadius=40)


    if circles is not None:
        circles = circles[0].astype("int")
        start_time = time.time()
        for (x, y, r) in circles:

            # 计算flu_image中对应圆形区域的平均灰度值
            avg = 0
            count = 0
            is_pos = 0
            new_r = 50
            for i in range(max(0, x - new_r), min(x + new_r, flu_image.shape[1])):
                for j in range(max(0, y - new_r), min(y + new_r, flu_image.shape[0])):
                    if (i - x) ** 2 + (j - y) ** 2 <= new_r ** 2:
                        avg += flu_image[j][i]
                        count += 1
            avg /= count

            # 如果灰度值大于阈值,则认为是阳性
            if avg > 130:
                cv2.circle(image, (x, y), r, (0, 0, 255), 2)
                cv2.circle(image, (x, y), 2, (0, 0, 255), 3)
                cv2.circle(flu_color_img, (x, y), r, (0, 0, 255), 2)
                cv2.circle(flu_color_img, (x, y), 2, (0, 0, 255), 3)
                is_pos = 1
            else:
                cv2.circle(image, (x, y), r, (0, 255, 0), 2)
                cv2.circle(image, (x, y), 2, (0, 255, 0), 3)
                cv2.circle(flu_color_img, (x, y), r, (0, 255, 0), 2)
                cv2.circle(flu_color_img, (x, y), 2, (0, 255, 0), 3)
                is_pos = 0

            #is_pos = avg
            #求圆心坐标与图像宽度的比值(保留五位小数)
            x_width = x / image.shape[1]
            y_height = y / image.shape[0]
            #求半径与图像宽度的比值
            r_width = r / image.shape[1]
            r_height = r / image.shape[0]
            loc = {'x_width': x_width, 'y_height': y_height, 'r_width': r_width, 'r_height': r_height, 'is_pos': is_pos}
            loc_array.append(loc)

        end_time = time.time()
        run_time = end_time - start_time
        print("计算灰度值程序运行时间为：", run_time, "秒", len(circles))


    cv2.imwrite(detect_file_name, image)
    cv2.imwrite(detect_flu_file_name,flu_color_img)
    return loc_array

# # Example usage:H:\DEEPLEARN\DPCR-images-detect\images\sample_0_2
# base_dir = 'E:/2025_06_19_14_36_28_359/sample_0_4'
# source_dir_name = base_dir + '/1008/'
# flu_sample_dir_name = base_dir + '/1001/'
# detect_dir_name = base_dir + '/detect/'
# detect_flu_dir_name = base_dir + '/flu_detect/'
# result_dir_name = base_dir + '/result/'


base_dir = r"H:\DEEPLEARN\20260513-remap\YOLO_VAL_SPLIT\ROX"

source_dir_name = base_dir + '/LED/'
#source_dir_name = base_dir + '/flou/'


flu_sample_dir_name = base_dir + '/flou/'
detect_dir_name = base_dir + '/detect/'
detect_flu_dir_name = base_dir + '/flu_detect/'
result_dir_name = base_dir + '/result/'


if not os.path.exists(result_dir_name):
    os.makedirs(result_dir_name)
if not os.path.exists(detect_flu_dir_name):
    os.makedirs(detect_flu_dir_name)
    
for root, dirs, files in os.walk(source_dir_name):
    for file in files:
        source_file_name = os.path.join(root, file)
        flu_file_name = os.path.join(flu_sample_dir_name, file)
        detect_file_name = os.path.join(detect_dir_name, file)
        detect_flu_file_name = os.path.join(detect_flu_dir_name, file)
        result_file_name = os.path.join(result_dir_name, file.split('.')[0] + '.txt')
        detected_locs = detect_droplets(source_file_name,flu_file_name, detect_file_name,detect_flu_file_name)
        json_output = json.dumps(detected_locs, indent=2)
        print(json_output)
        # 遍历json数组,将每个元素以 index+1 x_width y_height r_width r_height 的形式写入txt文件
        with open(result_file_name, 'w') as f:
            for index, loc in enumerate(detected_locs):
                 f.write(str(loc['is_pos']) + ' ' + str(loc['x_width']) + ' ' + str(loc['y_height']) + ' ' + str(
                     loc['r_width']*2.4) + ' ' + str(loc['r_height']*2.4) + '\n')
                #f.write(str(loc['is_pos']) + '\n')
        print("Detection result has been saved to: " + result_file_name)