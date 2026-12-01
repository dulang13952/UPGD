import argparse
import os
import cv2
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr


# settings
parser = argparse.ArgumentParser(description='Performance')
parser.add_argument('--input_dir', default='results/puie_ppm/mc',
                    help='folder with generated images')
parser.add_argument('--reference_dir', default='data/PUIE_self/test/label/O',
                    help='folder with reference images (same file names)')

opt = parser.parse_args()
print(opt)


im_path = opt.input_dir
re_path = opt.reference_dir
avg_psnr = 0
avg_ssim = 0
n = 0

for filename in os.listdir(im_path):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        continue
    if not os.path.exists(os.path.join(re_path, filename)):
        print(f'[skip] no reference for {filename}')
        continue
    print(im_path + '/' + filename)
    n = n + 1
    im1 = cv2.imread(im_path + '/' + filename)
    im2 = cv2.imread(re_path + '/' + filename)

    (h, w, c) = im2.shape
    im1 = cv2.resize(im1, (w, h))  # reference size

    score_psnr = psnr(im1, im2, data_range=255)
    score_ssim = ssim(im1, im2, data_range=255, channel_axis=2)

    avg_psnr += score_psnr
    avg_ssim += score_ssim

if n == 0:
    raise SystemExit('没有找到可比较的图片')

avg_psnr = avg_psnr / n
avg_ssim = avg_ssim / n
print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr))
print("===> Avg.SSIM: {:.4f} ".format(avg_ssim))





