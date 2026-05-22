

import os
import random

import numpy as np
import torch
from pathlib import Path
import pathlib
pathlib.PosixPath = pathlib.WindowsPath
from ultralytics.utils.plotting import Annotator, colors, save_one_box
from utils.general import check_img_size,cv2,non_max_suppression,scale_boxes
from utils.augmentations import letterbox
from models.experimental import attempt_download, attempt_load  # scoped to avoid circular import
import time
from utils.torch_utils import select_device, smart_inference_mode
from tqdm import tqdm
import tkinter as tk
from tkinter import filedialog
import matplotlib
import matplotlib.pyplot as plt_d


test_path = r"H:\DEEPLEARN\Conbine_imgs_all\2024-11-22\2024_04_25_16_11_01_713\sample_0_5\1001\1001_conbine_2.jpg"
save_path = r"H:\DEEPLEARN\DPCR-images-detect\images\test\anly\ "


def select_file():
    root = tk.Tk()
    root.withdraw()  # 隐藏主窗口
    file_path = filedialog.askopenfilename()
    print("Selected file:", file_path)
    return file_path

#获取对于原始图像的xy坐标
def get_orin_xy(source_box, x=0, y=0):

    if len(source_box) == 0:
        return source_box

    source_box = np.array(source_box)
    gain = 1.04575
    pad = (0.0, 4.28758)
    for box in source_box:
        box[0] -= pad[0]
        box[2] -= pad[0]
        box[1] -= pad[1]
        box[3] -= pad[1]

    for box in source_box:
        box[0] /= gain
        box[0].clip(0, 612)
        box[2] /= gain
        box[2].clip(0, 612)
        box[1] /= gain
        box[1].clip(0, 512)
        box[3] /= gain
        box[3].clip(0, 512)

        # 处理接缝处的半圆进行补宠完整  左上角 x1 b0  y1 b1    x2 b2   y2 b3
    for box in source_box:
        x_delta = box[2] - box[0]
        y_delta = box[3] - box[1]



        if y_delta < 40 and x_delta < 40:
            # 图像直角处 补到标准尺寸66
            if box[0] <= 2 and box[1] <= 2:  # 左上
                box[0] -= 66 - x_delta
                box[1] -= 66 - y_delta
            elif box[0] <= 2 and box[3] >= 510:          # 左下
                box[0] -= 66 - x_delta
                box[1] += 66 - y_delta
            elif box[2] >= 610 and box[1] <= 2:         # 右上
                box[2] += 66 - x_delta
                box[1] -= 66 - y_delta
            elif box[2] >= 610 and box[3] >= 510:        # 右下
                box[2] += 66 - x_delta
                box[3] += 66 - y_delta
        # Y轴被截断
        elif (x_delta / y_delta) > 1.25:
            # 图的上半部分
            if box[1] < 250:
                box[1] = box[1] - (x_delta - y_delta)
            # 图的下半部分
            else:
                box[3] = box[3] + (x_delta - y_delta)
        # #x轴被截断
        elif (y_delta / x_delta) > 1.25:
            # 图的左半边
            if box[0] < 306:
                box[0] = box[0] - (y_delta - x_delta)
            else:
                box[2] = box[2] + (y_delta - x_delta)


    #映射到大图坐标
    source_box[:, 0:4] = source_box[:,0:4].round()
    source_box[:, 0] += x
    source_box[:, 2] += x
    source_box[:, 1] += y
    source_box[:, 3] += y

    return source_box.tolist()
#去除重合框
def box_iou(box1,box2):
    area1 = (box1[2] - box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    lt = np.maximum(box1[:2],box2[:2])
    rb = np.minimum(box1[2:4],box2[2:4])

    wh = (rb - lt).clip(min=0)
    inter = wh[0]*wh[1]

    # union = area1 + area2 - inter

    #自定义IOU 改变IOU为重叠面积
    if area1 > area2:
        union = area2
    else:
        union = area1

    if union == 0 :
        return 1
    else:
        iou = inter/union

    return iou


def one_pice_img_detect(model,img_src,img_size,stride,device,augment=False, visualize=False):

    img = letterbox(img_src, img_size, stride=stride, auto=True)[0]

    # Convert
    img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0   # 0 - 255 to 0.0 - 1.0
    img = img[None]     # [h w c] -> [1 h w c]

    negtive_box=[]
    positive_box = []

    # inference
    pred = model(img, augment=augment, visualize=visualize)[0]
    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.15, max_det=1000)  #,agnostic=True 极大值抑制去重叠 这里手动去重叠，避免假阳性
    # plot label
    det1 = pred[0]

    #去重，液滴不会重叠
    for box in det1:
        if box[5] == 1:
            positive_box.append(box.tolist())
        else:
            negtive_box.append(box.tolist())
    for box1 in negtive_box:
        for box2 in positive_box:
            if box_iou(box1,box2) >0.7:
                positive_box.remove(box2)

    #删除置信度低的阳性点
    for box in positive_box:
        if box[4] < 0.4:
            positive_box.remove(box)

    print(positive_box)

    return positive_box, negtive_box

def delet_two_img(box_cnten1,box_cnten2,db_thred = 50, iou_thred=0.5):

    delet_buf = []

    for box1 in box_cnten1:
        box_cneter_1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
        for box2 in box_cnten2:
            box_cneter_2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
            if abs(box_cneter_1[0] - box_cneter_2[0]) < db_thred and abs(box_cneter_1[1] - box_cneter_2[1]) < db_thred:
                if box_iou(box1, box2) > iou_thred:
                    delet_buf.append(box1)
                    break

    # 不这么删除会有问题
    for box in delet_buf:
        box_cnten1.remove(box)

    return box_cnten1

def delet_DB(aim_box, db_thred = 50, iou_thred=0.5):
    # 去除重复

    delet_buf = []
    #拐角处
    for j in range(18):
        for i in range(3):
            num = 4*j+i
            aim_box[num] = delet_two_img(aim_box[num],aim_box[num+1],db_thred,iou_thred)
            aim_box[num] = delet_two_img(aim_box[num], aim_box[num + 4], db_thred, iou_thred)
            aim_box[num] = delet_two_img(aim_box[num], aim_box[num + 5], db_thred, iou_thred)
            aim_box[num+1] = delet_two_img(aim_box[num+1], aim_box[num + 4], db_thred, iou_thred)
            aim_box[num+1] = delet_two_img(aim_box[num+1], aim_box[num + 5], db_thred, iou_thred)
            aim_box[num+4] = delet_two_img(aim_box[num+4], aim_box[num + 5], db_thred, iou_thred)

    return aim_box, delet_buf


def delet_Cross_repet(aim_box, cross_box,db_thred = 50, iou_thred=0.5):

    for j in range(18):
        for i in range(3):
            num = 4*j+i
            aim_box[num] = delet_two_img(aim_box[num],cross_box[num+1],db_thred,iou_thred)
            aim_box[num] = delet_two_img(aim_box[num], cross_box[num + 4], db_thred, iou_thred)
            aim_box[num] = delet_two_img(aim_box[num], cross_box[num + 5], db_thred, iou_thred)
            aim_box[num + 1] = delet_two_img(aim_box[num + 1], cross_box[num + 0], db_thred, iou_thred)
            aim_box[num + 1] = delet_two_img(aim_box[num + 1], cross_box[num + 4], db_thred, iou_thred)
            aim_box[num + 1] = delet_two_img(aim_box[num + 1], cross_box[num + 5], db_thred, iou_thred)
            aim_box[num+4] = delet_two_img(aim_box[num+4], cross_box[num + 0], db_thred, iou_thred)
            aim_box[num+4] = delet_two_img(aim_box[num+4], cross_box[num + 1], db_thred, iou_thred)
            aim_box[num+4] = delet_two_img(aim_box[num+4], cross_box[num + 5], db_thred, iou_thred)
            aim_box[num+5] = delet_two_img(aim_box[num+5], cross_box[num + 0], db_thred, iou_thred)
            aim_box[num+5] = delet_two_img(aim_box[num+5], cross_box[num + 1], db_thred, iou_thred)
            aim_box[num+5] = delet_two_img(aim_box[num+5], cross_box[num + 4], db_thred, iou_thred)

    return aim_box


def average_gray(image,center,r):

    radius = r  # 半径
    color = (255,)  # 灰度值

    # 创建圆形掩膜
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    #mask[20:100, 20:100] = 255  # 将ROI设置为白色（255）
    cv2.circle(mask, center, radius, color, -1)  # -1 表示填充

    # 计算圆形区域的平均灰度值
    mean_value = cv2.mean(image,mask)[0]

    return mean_value

# 功能：单图像推理
def run_image(image_path, save_path, img_size=640, stride=32, draw_circle = False, augment=False, visualize=False):

    weights = r'H:\DEEPLEARN\yolov5\user_test\D-PCR-SLIP\best.pt'
    device = ''
    save_path += os.path.basename(image_path)

    # 导入模型
    device = select_device(device)
    model = attempt_load(weights,device = device )
    img_size = check_img_size(img_size, s=stride)
    names = model.names
    # Padded resize
    img0 = cv2.imread(image_path)

    #一整幅图坐标点信息
    positive_all=[]
    negetive_all=[]

    for j in tqdm(range(19),desc="图像识别"):
        for i in range(4):
                box = (612 * i, 512 * j, 612 * (i + 1), 512 * (j + 1))
                slice = img0[box[1]:box[3],box[0]:box[2]].copy()
                start_time = time.time()
                positive, negetive = one_pice_img_detect(model,slice,img_size,stride,device)
                positive = get_orin_xy(positive, box[0], box[1])
                negetive = get_orin_xy(negetive, box[0], box[1])

                positive_all.append(positive)
                negetive_all.append(negetive)
    #去重
    positive_all, delet_buf = delet_DB(positive_all,70,0.3)
    negetive_all, delet_buf = delet_DB(negetive_all,70,0.3)

    #去除交叉重复
    positive_all = delet_Cross_repet(positive_all,negetive_all,70,0.3)

    positive_conbine=[]
    negetive_conbine=[]
    for data in positive_all:
        positive_conbine += data
    for data in negetive_all:
        negetive_conbine += data

    print(positive_conbine)

    # #计算灰度值
    mean_data_positive =[]
    mean_data_negetive = []
    # for point in tqdm(positive_conbine,desc="计算阳性点灰度值"):
    #     center = (int((point[0] + point[2])/2), int((point[1] + point[3])/2))
    #     mean_data_positive.append(average_gray(img0,center,int((point[2]-center[0])*0.7)))
    #
    # for point in tqdm(negetive_conbine,desc="计算阴性点灰度值"):
    #     center = (int((point[0] + point[2])/2), int((point[1] + point[3])/2))
    #     mean_data_negetive.append(average_gray(img0,center,int((point[2]-center[0])*0.7)))

    if draw_circle :
        for point in negetive_conbine:
            center = (int((point[0] + point[2])/2), int((point[1] + point[3])/2))
            cv2.circle(img0, center, int((point[2]-center[0])*0.7), (0,255,0),2)
        for point in positive_conbine:
            center = (int((point[0] + point[2])/2), int((point[1] + point[3])/2))
            cv2.circle(img0, center, int((point[2]-center[0])*0.7), (0,0,255),3)
    else:
        for point in negetive_conbine:
            cv2.rectangle(img0,(int(point[0]),int(point[1])),(int(point[2]),int(point[3])),(0,255,0),1)
        for point in positive_conbine:
            cv2.rectangle(img0,(int(point[0]),int(point[1])),(int(point[2]),int(point[3])),(0,0,255),2)

    for j in range(19):
        for i in range(4):
            box = (612 * i, 512 * j, 612 * (i + 1), 512 * (j + 1))
            cv2.rectangle(img0,(box[0],box[1]),(box[2],box[3]),(0,0,255),2)

    cv2.imwrite(save_path, img0)

    return mean_data_positive, mean_data_negetive


#数据按平均数聚拢
def data_aggregation(data,k=0.15,dob = 1.0):
    re_data = []
    data = np.multiply(data,30)
    ave = np.mean(data)
    for point in data:
        x_1 = point - ave
        y_1 = dob*((1 / (1 + np.exp(-k * x_1))) - 0.5)
        point = point - abs(x_1) * y_1
        re_data.append(point)

    return re_data



plot_data_pos, plot_data_neg =  run_image(select_file(),save_path,draw_circle=True)


# plot_data_pos = data_aggregation(plot_data_pos)
# plot_data_neg = data_aggregation(plot_data_neg)
#
# positive_ave = np.mean(plot_data_pos)
# negetive_ave = np.mean(plot_data_neg)
# if negetive_ave > 1000:
#     num = negetive_ave - 1000
#     plot_data_neg = np.subtract(plot_data_neg,num)
#
# negetive_ave = np.mean(plot_data_neg)


# x = np.arange(0, len(plot_data_pos)+len(plot_data_neg))
# random.shuffle(x)
# if len(plot_data_pos):
#     plt_d.scatter(x[:len(plot_data_pos)], plot_data_pos,c="red",s=2)
#     plt_d.axhline(positive_ave,color="r", linestyle='--')
#
# if len(plot_data_neg):
#     plt_d.scatter(x[len(plot_data_pos):], plot_data_neg,c="blue",s=2)
#     plt_d.axhline(negetive_ave, color="b", linestyle='--')
#
# plt_d.savefig("ll.png")

# img_show = cv2.imread("ll.png")
# cv2.imshow("散点图",img_show)
# cv2.waitKey(0)