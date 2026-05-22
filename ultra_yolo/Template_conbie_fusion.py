

import cv2
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import copy
import time


# 使用img2 亮度取校准img1  img1 为待拼接
#待拼接图为底部亮度 芯片中间底部靠边处图有阴性影响亮度判断
def bright_banlance(img1, img2):
    if img1 is None or img2 is None:
        return None

    bright_are_1_left = img1[img1.shape[0] - 1100:img1.shape[0]-900, 0:50]
    bright_are_1_right = img1[img1.shape[0] - 1100:img1.shape[0]-900, img1.shape[1] - 50:img1.shape[1]]
    bright_are_2_left = img2[img2.shape[0] - 1100:img2.shape[0]-900, 0:50]
    bright_are_2_right = img2[img2.shape[0] - 1100:img2.shape[0]-900, img2.shape[1] - 50:img2.shape[1]]
    bright_low_1 = min(np.mean(bright_are_1_left), np.mean(bright_are_1_right))
    bright_low_2 = min(np.mean(bright_are_2_left), np.mean(bright_are_2_right))

    # bright_are_2_bottom = img2[img2.shape[0] - 50:img2.shape[0], 1024:1424]
    # bright_low_2 = np.mean(bright_are_2_bottom)

    img1 = cv2.convertScaleAbs(img1, None, None, bright_low_2 - bright_low_1)

    return img1


def calWeight(d, k):
    '''
    :param d: 融合重叠部分直径
    :param k: 融合计算权重参数
    :return:
    '''

    x = np.arange(-d / 2, d / 2)
    y = 1 / (1 + np.exp(-k * x))
    return y


def img_sin_fusion(img1, img2, overlap,width_offset = 0):

    row = img2.shape[0]
    col = img2.shape[1]
    #计算权重数组
    w = calWeight(overlap, 0.05)  # k=5 这里是超参
    w = np.reshape(w, (overlap, 1))
    w_expand = np.tile(w, (1, 3*col))
    w_expand = np.reshape(w_expand, (overlap,col, 3))

    #建立新图
    re_width = img2.shape[1]
    re_height = img2.shape[0] + img1.shape[0] - overlap
    result = np.zeros((re_height,re_width,3),dtype=np.uint8)

    #填充最底部图
    result[re_height - row:,:] = img2

    if width_offset >= 0:
        # 填充重叠部分
        result[re_height-row:re_height-row+overlap,width_offset:re_width] \
            = ((1 - w_expand[:,width_offset:re_width])
            * img1[img1.shape[0]-overlap:img1.shape[0],0:re_width-width_offset]
             +w_expand[:,width_offset:re_width] * img2[:overlap, width_offset:])
        # 填充上半部分
        result[:img1.shape[0]-overlap,width_offset:result.shape[1]] \
            = img1[:img1.shape[0]-overlap,0:img1.shape[1] - width_offset]
    else:
        # 填充重叠部分
        result[re_height-row:re_height-row+overlap,0:re_width+width_offset] \
            = ((1 - w_expand[:,0:re_width+width_offset])
            * img1[img1.shape[0]-overlap:img1.shape[0],0-width_offset:re_width]
             +w_expand[:,0:re_width+width_offset] * img2[:overlap, 0:re_width+width_offset])

        # 填充上半部分
        result[:img1.shape[0]-overlap,0:result.shape[1]+width_offset] \
            = img1[:img1.shape[0]-overlap,0- width_offset:img1.shape[1] ]
    return result


def template_combine_PIC(img1,img2):    #拼接上一幅图在前
    '''
    图像加权融合
    :param img1:
    :param img2:
    :param last_dbl_correct: 上一次拼接横向偏移校正开关 正常一幅图横向偏移同向，不会反向
    :return:
    '''

    if img1 is None or img2 is None:
        return None

    #先进行亮度调整
    img1 = bright_banlance(img1,img2)

    src_height_start = 80
    src_width_start = 74
    # 取画面顶部 从高 80 - 280 宽30-2330 重叠部分，与另一幅图相匹配
    sr_c = img2[src_height_start:src_height_start+200, src_width_start:src_width_start+2300]
    aim_img = img1[1500:img1.shape[1], :]     #取画面底端从高 1500 - 2048 部分 作为匹配待选区

    # 按照不同方式匹配
    # TM_CCOEFF_NORMED  取最大值作为最优解 大于0.2匹配
    results = cv2.matchTemplate(aim_img, sr_c, cv2.TM_CCOEFF_NORMED)
    minValue, maxValue, minLoc, maxLoc = cv2.minMaxLoc(results)
    img_dbl_width = src_width_start - maxLoc[0]  # 获取纵向偏差

    #横向偏差太大则认为匹配错误 错误阈值 正负50
    if maxValue < 0.2 or abs(img_dbl_width) > 50:
        #换另一种
        results = cv2.matchTemplate(aim_img, sr_c, cv2.TM_CCORR_NORMED)
        minValue, maxValue, minLoc, maxLoc = cv2.minMaxLoc(results)
        img_dbl_width = src_width_start - maxLoc[0]  # 获取纵向偏差
        if maxValue < 0.9 and abs(img_dbl_width) > 40:
            return None

    img_dbl_height =548 - maxLoc[1] + src_height_start   #获取重叠部分高度 竖直拼接
    img_dbl_width = src_width_start - maxLoc[0]    #获取纵向偏差


    # #判断是否进行横向偏移校正
    # if last_dbl_correct is True:
    #     if img2.shape[1] > 1.5*img1.shape[1]:
    #         if ((last_dbl_correct >= 0) != (img_dbl_width >= 0)):
    #             img_dbl_width = 0
    #             print("opp")
    #         else:
    #             last_img_dbl_width = img_dbl_width
    #     else:
    #         last_img_dbl_width = img_dbl_width
    # else:
    #     last_img_dbl_width = img_dbl_width

    #加权平均拼接消除接缝
    result = img_sin_fusion(img1,img2,img_dbl_height,img_dbl_width)

    return  result


def combine_hard(img1,img2):    #拼接上一幅图在前
    if img1 is None or img2 is None:
        return None

    result = img_sin_fusion(img1,img2,530)

    return result


def auto_conbine(img1,img2):
    result = template_combine_PIC(img1,img2)
    if result is not None:
        return result
    else:
        result = combine_hard(img1, img2)
        print("硬拼接")
        return result

# source_path = r"I:\old\2024_06_19_09_46_20_634\sample_0_2\1001"
# out_put_path = "H:/DEEPLEARN/DPCR_images_montage/out_put/"
#
# num = [[5,4,3,2,1,0],[6,7,8,9,10,11],[17,16,15,14,13,12],[18,19,20,21,22,23]]
#
# start_time = time.time()
#
# for m in range(4):
#     img1 = cv.imread(source_path+r'\{}.bmp'.format(num[m][0]))
#     img2 = cv.imread(source_path+r'\{}.bmp'.format(num[m][1]))
#     re = auto_conbine(img2,img1)
#     if re is None:
#         break
#     for n in range(4):
#         img1 = cv.imread(source_path+r'\{}.bmp'.format(num[m][n+2]))
#         re = auto_conbine(img1,re)
#         if re is None:
#             break
#     if re is not None:
#         cv.imwrite(out_put_path+"{}conbine.jpg".format(m),re)
#         print(out_put_path+"{}conbine.jpg".format(m))
#
# end_time = time.time()
# execution_time = end_time - start_time
# print("程序运行时间为：", execution_time, "秒")
#

