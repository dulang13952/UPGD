> **Fork note.** This is a fork of [jgy0/UPGD](https://github.com/jgy0/UPGD),
> the official code of *A Lightweight Polarization-Guided Plug-in for Underwater
> Image Enhancement* (Ju et al., **IEEE TCSVT 2025**).
> The upstream repository does **not** declare a license; all original code
> remains © its authors. I keep this fork for my own experiments: adapting the
> polarization plug-in to my self-built underwater polarization dataset
> (tank-captured, paired GT), plus retraining and evaluation.
>
> **本仓库说明**：fork 自 jgy0/UPGD（TCSVT 2025 官方实现）。上游未声明许可证，
> 原有代码版权归原作者。我在此基础上新增 `puie_ppm/`、`ushape_ppm/` 两个模块，
> 完成数据接口改造与重训，日志与结果可视化放在对应目录内。

## 我的改动 My changes

- `puie_ppm/` — PUIE 主干适配自建数据集（数据接口改造、重训），含训练日志与结果可视化
- `ushape_ppm/` — U-shape 主干同上
- 输出可视化位于各模块的 `results/` 与 `img/` 目录

## 我的复现结果 My results

合成数据集（自建，场景隔离划分）:

| 配置 | PSNR | SSIM |
|---|---|---|
| 原始 PUIE（官方权重） | 14.54 | 0.583 |
| 微调主干（关插件） | 16.45 | 0.600 |
| 微调主干 + 插件 | 18.11 | 0.520 |

插件净增益 **+1.66 dB**，方向与原文一致；SSIM 下降的原因见论文讨论。

---

A Lightweight Polarization-Guided Plug-in for Underwater Image
Enhancement
<img src="https://github.com/jgy0/UPGD/blob/main/img/upgd33.png">
## Introduction
In this project, we use Ubuntu 22.04.3 LTS, Python 3.10.13, Pytorch 2.1.1 cuda11.8 and one NVIDIA RTX 3090 GPU.

## datasets
in the paper, we mainly used two polarization datasets
<ol>
<li>RGBP-UIE</li> 
<li>UCPD</li>

</ol> 
you can get them by follow      

<a href="https://github.com/yudongLi-dlmu/RGBP-UIE">RGBP-UIE</a>    

<a href="https://github.com/jgy0/UPGD/blob/main/dataset/readme.md">UCPD</a>  

In the generalization experiment, we used two classic datasets and performed random splitting. [LSUI and UIEBD](https://pan.baidu.com/s/10cw8KLKZEkEhUkLpkHCqdQ?pwd=3ph5 )



### Ushape+PPM

#### Test
First, you need to download the [trained model weights](https://drive.google.com/drive/folders/1AOBtjGVVCA4w3jR5agVwh-A_pYUWiVg3?usp=drive_link), or retrain the model weights yourself. [Baidu Netdisk](https://pan.baidu.com/s/1AumnlX634cOP2I4dfRkqoA?pwd=zhth )(zhth )

In the article we tested a total of three datasets, if you need to test the indoor dataset, run test.py, outdoor dataset, run test_real2.py, ucpd dataset run
test_real_opt_data.py. They all load the same weight file, only slightly different in the data processing part.

#### Training

When you train your model, First, download the  [pre-training model](https://drive.google.com/file/d/19a_kDJTT5S96kzwQntEMhSxAPYw4xY2P/view), then you only need to run train_domain.py (with Domain-adversarial Training). Or you can use the simplified version train.py


### PUIE+PPM

You just need to download our code; the other files that need to be executed for the train and test methods are the same as the [original project code](https://github.com/zhenqifu/puie-net).

### ucolor+PPM
You just need to download our code; the other files that need to be executed for the train and test methods are the same as the [original project code](github.com/CV-Reimplementation/Ucolor-Reimplementation).

 
## Citation
```
@article{ju2025lightweight,
  title={A Lightweight Polarization-Guided Plug-in for Underwater Image Enhancement},
  author={Ju, Guangyao and Zhang, Jiqing and Zang, Jingqi and Li, Yafeng and Li, Yudong and Mi, Zetian and Yang, Xin and Wang, Huibing and Fan, Jiarui and Fu, Xianping},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  year={2025},
  publisher={IEEE}
}
```

## Acknowledgement

Our code is based on [Ushape](https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement), [PUIE](https://github.com/zhenqifu/puie-net), and [Ucolor](github.com/Li-Chongyi/Ucolor). Thanks for their outstanding contributions.
