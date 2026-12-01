import cv2
import numpy as np
import os
import shutil

def crop_lower_middle(img, target_size=256, window_size=512):
    """
    先截取一个 512x512 的区域，包含完整物体和适量背景，
    然后再将其等比例缩小到网络所需的目标大小 256x256。
    """
    H, W = img.shape[:2]
    
    # 防止设定的截取窗口超过原图本身的尺寸
    window_size = min(window_size, H, W)

    # 计算 X 轴起点 (水平居中)
    start_x = max(0, W // 2 - window_size // 2)
    end_x = start_x + window_size
    
    # 计算 Y 轴起点 (下半部分居中)
    # 设定裁剪框的中心在图像高度的 3/4 处
    center_y = int(H * 0.75)
    start_y = max(0, center_y - window_size // 2)
    end_y = start_y + window_size
    
    # 如果截取框超出了图像底部边界，则强制贴底对齐
    if end_y > H:
        end_y = H
        start_y = max(0, H - window_size)

    # 1. 截取包含物体和背景的大图区域 (512x512)
    cropped_region = img[start_y:end_y, start_x:end_x]
    
    # 2. 将大图缩小到标准的 256x256 尺寸
    # cv2.INTER_AREA 是最适合缩小图像的插值算法，能最大程度保留清晰度
    final_img = cv2.resize(cropped_region, (target_size, target_size), interpolation=cv2.INTER_AREA)

    return final_img


def process_and_reorganize_dataset(source_root, target_root):
    # 获取源目录下所有的子文件夹
    subdirs = [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d))]
    
    # 找到 gt 文件夹的绝对路径 (用于后续复制参考图像)
    gt_source_dir = os.path.join(source_root, 'gt')
    has_gt = os.path.exists(gt_source_dir)
    if not has_gt:
        print("【提示】未检测到独立的 'gt' 文件夹，将不会生成 test_gt 目录。")

    for subdir_name in subdirs:
        # 排除掉 gt 文件夹本身，只处理 2ml, 3.8ml 等数据文件夹
        if subdir_name.lower() == 'gt':
            continue
            
        current_source_dir = os.path.join(source_root, subdir_name)
        
        # 为当前子文件夹(如 3.8ml) 创建标准测试集结构的输出目录
        current_target_dir = os.path.join(target_root, subdir_name)
        out_rgb_dir = os.path.join(current_target_dir, 'test_rgb')
        out_aop_dir = os.path.join(current_target_dir, 'AOP')
        out_dop_dir = os.path.join(current_target_dir, 'DOP')
        
        os.makedirs(out_rgb_dir, exist_ok=True)
        os.makedirs(out_aop_dir, exist_ok=True)
        os.makedirs(out_dop_dir, exist_ok=True)
        
        if has_gt:
            out_gt_dir = os.path.join(current_target_dir, 'test_gt')
            os.makedirs(out_gt_dir, exist_ok=True)

        print(f"\n正在处理子文件夹: {subdir_name} ...")
        
        # 遍历当前目录下的文件，寻找 0 度偏振图像作为识别基准
        for file in os.listdir(current_source_dir):
            # 匹配形如 image_1_0.png 的文件
            if file.startswith('image_') and file.endswith('_0.png'):
                # 提取纯数字 ID (例如从 image_1_0.png 中提取出 '1')
                file_id = file.replace('image_', '').replace('_0.png', '')
                
                # 定义源文件的完整路径
                img_rgb_src = os.path.join(current_source_dir, f"image_{file_id}.png")
                img_0_src = os.path.join(current_source_dir, f"image_{file_id}_0.png")
                img_45_src = os.path.join(current_source_dir, f"image_{file_id}_45.png")
                img_90_src = os.path.join(current_source_dir, f"image_{file_id}_90.png")
                img_135_src = os.path.join(current_source_dir, f"image_{file_id}_135.png")
                
                # 检查所需文件是否齐全
                if not (os.path.exists(img_rgb_src) and os.path.exists(img_45_src) and 
                        os.path.exists(img_90_src) and os.path.exists(img_135_src)):
                    print(f"  [跳过] ID: {file_id} 缺失 RGB 或某个角度的偏振图像。")
                    continue
                
                print(f"  -> 截取并转换 ID: {file_id}")
                
                # 使用提取出的纯数字进行重命名，例如 1.png
                save_filename = f"{file_id}.png"
                
                # ----------------- 1. 读取、截取并保存彩色 RGB 图 -----------------
                img_rgb = cv2.imread(img_rgb_src)
                if img_rgb is not None:
                    img_rgb_cropped = crop_lower_middle(img_rgb)
                    cv2.imwrite(os.path.join(out_rgb_dir, save_filename), img_rgb_cropped)
                
                # ----------------- 2. 读取、截取并保存 GT 图像 (如果存在) -----------------
                if has_gt:
                    gt_img_src = os.path.join(gt_source_dir, f"image_{file_id}.png")
                    if os.path.exists(gt_img_src):
                        gt_img = cv2.imread(gt_img_src)
                        if gt_img is not None:
                            gt_img_cropped = crop_lower_middle(gt_img)
                            cv2.imwrite(os.path.join(out_gt_dir, save_filename), gt_img_cropped)
                    else:
                        print(f"    [注意] 未找到 ID: {file_id} 的对应 GT 图像。")

                # ----------------- 3. 读取偏振原图，截取后计算 AOP 和 DOP -----------------
                I_0 = crop_lower_middle(cv2.imread(img_0_src)).astype(np.float32)
                I_45 = crop_lower_middle(cv2.imread(img_45_src)).astype(np.float32)
                I_90 = crop_lower_middle(cv2.imread(img_90_src)).astype(np.float32)
                I_135 = crop_lower_middle(cv2.imread(img_135_src)).astype(np.float32)

                # 计算 Stokes 参数
                S0 = I_0 + I_90
                S1 = I_0 - I_90
                S2 = I_45 - I_135

                # 计算偏振度 DoLP
                DoLP = np.sqrt(S1**2 + S2**2) / (S0 + 1e-8)
                DoLP_img = np.clip(DoLP * 255, 0, 255).astype(np.uint8)

                # 计算偏振角 AoLP
                AoLP = 0.5 * np.arctan2(S2, S1)
                AoLP_img = ((AoLP + np.pi / 2) / np.pi) * 255
                AoLP_img = np.clip(AoLP_img, 0, 255).astype(np.uint8)

                # 保存计算出的偏振特征图
                cv2.imwrite(os.path.join(out_aop_dir, save_filename), AoLP_img)
                cv2.imwrite(os.path.join(out_dop_dir, save_filename), DoLP_img)

    print("\n 所有子文件夹处理完成！测试集结构已按 512->256 的截取要求生成。")

if __name__ == "__main__":
    # 【请修改为您的实际输入路径】
    SOURCE_DIRECTORY = '/home/zhang/downloads/ushape_ppm/test3/有偏/' 
    
    # 【生成的标准测试集会保存在这里】
    TARGET_DIRECTORY = './Processed_TestSet' 
    
    process_and_reorganize_dataset(SOURCE_DIRECTORY, TARGET_DIRECTORY)