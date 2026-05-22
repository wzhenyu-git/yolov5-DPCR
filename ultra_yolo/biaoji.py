

import os
import random
import sys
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
from multiprocessing import Pool
import  glob
import numba
import csv

from conbine_all import conbine_all



test_path = r"H:\DEEPLEARN\Conbine_imgs_all\2024-11-22\2024_11_19_10_14_12_509\sample_1_3\1003_conbine_0.jpg"
save_path = r"H:\DEEPLEARN\DPCR-images-detect\images\test\anly\ "

def select_folder():
    """
    获取用户选择的路径
    参数:None
    返回:路径
    """
    # 创建一个Tkinter窗口
    root = tk.Tk()
    # 隐藏根窗口，只显示对话框
    root.withdraw()
    # 打开文件夹选择对话框，并获取选择的文件夹路径
    folder_selected = filedialog.askdirectory()
    # 如果用户选择了文件夹，则打印路径
    root.destroy()
    if folder_selected :
        return folder_selected
    else:
        return None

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

def delet_element(src_buf,delet_buf):

    for delet_data in delet_buf:
        src_buf.remove(delet_data)
    delet_buf.clear()

    return src_buf, delet_buf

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
    delet_buf =[]
    for box in det1:
        if box[5] == 1:
            positive_box.append(box.tolist())
        else:
            negtive_box.append(box.tolist())
    for box1 in negtive_box:
        for box2 in positive_box:
            if box_iou(box1,box2) >0.7:
                delet_buf.append(box2)

        positive_box, delet_buf = delet_element(positive_box, delet_buf)

    #删除置信度低的阳性点

    for box in positive_box:
        if box[4] < 0.4 and len(positive_box) < 10:
            delet_buf.append(box)
        elif abs(box[0] - box[2]) < 30:
            delet_buf.append(box)

    positive_box, delet_buf = delet_element(positive_box, delet_buf)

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

@numba.jit
def average_gray(image,center,r,thred):

    # radius = r  # 半径
    # color = (255,)  # 灰度值
    #
    # # 创建圆形掩膜
    # mask = np.zeros(image.shape[:2], dtype=np.uint8)
    # #mask[20:100, 20:100] = 255  # 将ROI设置为白色（255）
    # cv2.circle(mask, center, radius, color, -1)  # -1 表示填充
    #
    # # 计算圆形区域的平均灰度值
    # mean_value = cv2.mean(image,mask)[0]

    mean_value = 0
    avg = 0
    count = 0

    x = center[0]
    y = center[1]
    new_r = r
    for i in range(max(0, x - new_r), min(x + new_r, image.shape[1])):
        for j in range(max(0, y - new_r), min(y + new_r, image.shape[0])):
            if (i - x) ** 2 + (j - y) ** 2 <= new_r ** 2:
                avg += image[j][i]
                count += 1

    if count != 0:
        mean_value = avg/count

    return mean_value, thred


def average_all(positive_conbine,negetive_conbine,img0):
    mean_data_positive=[]
    mean_data_negetive=[]
    for point in positive_conbine:
        center = (int((point[0] + point[2])/2), int((point[1] + point[3])/2))
        mean_data_positive.append(average_gray(img0,center,int((point[2]-center[0])*0.7),point[4]))

    for point in negetive_conbine:
        center = (int((point[0] + point[2])/2), int((point[1] + point[3])/2))
        mean_data_negetive.append(average_gray(img0,center,int((point[2]-center[0])*0.7),point[4]))

    return mean_data_positive,mean_data_negetive


# 功能：单图像推理
def run_image(image_path, save_path, img_size=640, stride=32, draw_circle = False, augment=False, visualize=False):

    weights = r'H:\DEEPLEARN\yolov5\user_test\D-PCR-SLIP\best.pt'
    device = ''
    save_path += "/result/"
    if not os.path.exists(save_path):
        os.makedirs(save_path)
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

    #计算灰度值
    mean_data_positive =[]
    mean_data_negetive = []


    start_time  = time.time()
    flu_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    #jit加速
    mean_data_positive, mean_data_negetive = average_all(positive_conbine,negetive_conbine,flu_image)

    end_time = time.time()
    run_time = end_time - start_time
    print("计算灰度值程序运行时间为：", run_time, "秒")

    delet_point_buf =[]
    pos_num = len(mean_data_positive)
    ave_positive = np.mean([d[0] for d in mean_data_negetive])
    for d_point in mean_data_positive:
        if pos_num < 3 and d_point[1] < 0.8:
            delet_point_buf.append(d_point)
        elif d_point[1] < 0.8 and (d_point[0] - ave_positive) < 50:
            delet_point_buf.append(d_point)

    mean_data_positive, delet_point_buf = delet_element(mean_data_positive, delet_point_buf)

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

def get_all_file_names(folder_path):
    file_names = []
    for file_path in glob.glob(folder_path + '/*'):
        if os.path.isfile(file_path):
            file_names.append(os.path.basename(file_path))
    return file_names

def detect_one_sample(path):

    path_sample = get_all_file_names(path)
    if path_sample is None:
        sys.exit()

    plot_data_pos = []
    plot_data_neg = []

    print(path,path_sample)

    all_start_time = time.time()

    for img in path_sample:
        plot_data_pos1, plot_data_neg1 = run_image(path+"/"+img, path, draw_circle=True)
        plot_data_pos = plot_data_pos + [pos[0] for pos in plot_data_pos1]
        plot_data_neg = plot_data_neg + [neg[0] for neg in plot_data_neg1]


    all_end_time = time.time()
    all_run_time = all_end_time - all_start_time
    print("程序总运行时间为：", all_run_time, "秒")

    positive_ave = 0
    negetive_ave = 0

    if len(plot_data_pos):
        plot_data_pos = data_aggregation(plot_data_pos)
        positive_ave = np.mean(plot_data_pos)
    if len(plot_data_neg):
        plot_data_neg = data_aggregation(plot_data_neg)
        negetive_ave = np.mean(plot_data_neg)
    # if negetive_ave > 1000:
    #     num = negetive_ave - 1000
    #     plot_data_neg = np.subtract(plot_data_neg,num)
    #negetive_ave = np.mean(plot_data_neg)

    #再次去除假阳性
    delet_buf =[]
    for pos_data in plot_data_pos:
        if pos_data - negetive_ave < 1500:
            delet_buf.append(pos_data)

    for delet_data in delet_buf:
        plot_data_pos.remove(delet_data)
        plot_data_neg.append(delet_data)
    delet_buf.clear()

    nongdu = - np.log(len(plot_data_neg)/(len(plot_data_neg)+len(plot_data_pos)))/0.000523
    print("样本浓度:", nongdu)
    x = np.arange(0, len(plot_data_pos)+len(plot_data_neg))
    random.shuffle(x)
    if len(plot_data_pos):
        plt_d.scatter(x[:len(plot_data_pos)], plot_data_pos,c="red",s=2)
    if len(plot_data_neg):
        plt_d.scatter(x[len(plot_data_pos):], plot_data_neg,c="blue",s=2)

    # 写入CSV文件
    with open('output.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(plot_data_pos)

    # 写入CSV文件
    with open('output1.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(plot_data_neg)


    y_aix = plt_d.ylim()
    if y_aix[1] < 7000:
        plt_d.ylim(y_aix[0],7000)

    plt_d.savefig(path+"/result/result.png")
    img_show = cv2.imread(path+"/result/result.png")
    cv2.putText(img_show, "Pn:{} Nn:{}  {:.1f}copy/ul".format(len(plot_data_pos),len(plot_data_neg),nongdu), (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (213, 110, 28), 2)
    #cv2.imshow("散点图",img_show)
    cv2.imwrite(path+"/result/result.png",img_show)
    #cv2.waitKey(0)

    plt_d.clf()
    plt_d.close()


def get_directories(path):
    """获取路径下所有文件夹"""
    if path is None:
        return None
    return [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]

if __name__ == "__main__":


    #path = select_folder()
    path = conbine_all()
    if "sample" in path:
        flu_chanel = get_directories(path)
        for flu in flu_chanel:
            detect_one_sample(path + "/"+ flu)
    else:
        path_all = get_directories(path)
        for path_sample in path_all:
            flu_chanel = get_directories(path+"/"+path_sample)
            for flu in flu_chanel:
                detect_one_sample(path+"/"+path_sample + "/"+ flu)