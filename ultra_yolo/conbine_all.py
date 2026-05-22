import cv2
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import copy
#自制图像拼接库
import Template_conbie_fusion as tfb

import tkinter as tk
from tkinter import filedialog
import os
import time
import datetime


img_save_path = "H:/DEEPLEARN/Conbine_imgs_all/"
current_date = str(datetime.datetime.now().date())
img_save_path = img_save_path + current_date + "/"

# print(img_save_path)
#
# if not os.path.exists(img_save_path):
#     os.makedirs(img_save_path)

def minilize_img(img):
    dim = (int(img.shape[1]*0.4),int(img.shape[0]*0.4))
    return cv.resize(img,dim,interpolation=cv2.INTER_AREA)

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


def get_directories(path):
    """获取路径下所有文件夹"""
    if path is None:
        return None
    return [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]

def conbine_all():

    num_normal = [[5,4,3,2,1,0],[6,7,8,9,10,11],[17,16,15,14,13,12],[18,19,20,21,22,23]]
    num_rever = [[0,1,2,3,4,5],[11,10,9,8,7,6],[12,13,14,15,16,17],[23,22,21,20,19,18]]
    path = select_folder()


    #获取保存图片路径名称 自己保存数据用
    folder_name = path.split("/")
    aim_save_name = folder_name[len(folder_name)-1]


    path_sample = get_directories(path)

    if path_sample is not  None:
        path_channel = [get_directories(path+"/"+m) for m in path_sample]
    if path_sample is None or len(path_sample) == 0: return None

    #用于统计第几个sample
    sample_cnt = 0
    for sample in path_sample:
        smple_up_down = sample.split("_")[1]
        if smple_up_down == "0":
            num = num_normal
        elif smple_up_down == "1":
            num = num_rever
        else:
            break

        sample_cnt = sample_cnt + 1
        for channel_select in path_channel[sample_cnt-1]:
            start_time = time.time()
            if channel_select.isdigit() is False or channel_select == "1008": break
            for m in range(4):
                img1 = cv.imread(path+"/"+sample+"/"+channel_select+'/{}.bmp'.format(num[m][0]))
                img2 = cv.imread(path+"/"+sample+"/"+channel_select+'/{}.bmp'.format(num[m][1]))
                re = tfb.auto_conbine(img2,img1)
                if re is None:
                    break
                for n in range(4):
                    img1 = cv.imread(path+"/"+sample+"/"+channel_select+'/{}.bmp'.format(num[m][n+2]))
                    re = tfb.auto_conbine(img1,re)
                    if re is None:
                        break
                if re is not None:
                    #cv.imwrite(path+"/"+sample+"/conbine_result/"+channel_select+"_conbine_{}.jpg".format(m),re)
                    # print(path+"/"+sample+"/conbine_result/"+channel_select+"_conbine_{}.jpg".format(m))
                    #保存本地文件
                    Local_file_path = img_save_path + aim_save_name + "/"+ sample +"/" + channel_select +"/"
                    if not os.path.exists(Local_file_path):
                        os.makedirs(Local_file_path)

                    cv.imwrite(Local_file_path+channel_select+"_conbine_{}.jpg".format(m), re)
                    print(Local_file_path+channel_select+"_conbine_{}.jpg".format(m))

            end_time = time.time()
            execution_time = end_time - start_time
            print(sample+channel_select+"程序运行时间为：", execution_time, "秒")

    return img_save_path + aim_save_name


#print(conbine_all())