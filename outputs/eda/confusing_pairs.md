# 易混淆品种候选

## 说明

下面第一部分是用「每类缩略图平均 RGB」距离算出的视觉相近候选，只是廉价代理指标，**不能替代真实混淆矩阵**。
训练出模型后请用 `outputs/confusion_matrix` 更新这份列表，并把结果写进报告的错误分析。

## 平均颜色最接近的 15 对

| 类别 A | 类别 B | 平均 RGB 距离 |
|---|---|---|
| shiba_inu | yorkshire_terrier | 1.24 |
| basset_hound | beagle | 1.44 |
| Bengal | miniature_pinscher | 1.53 |
| pug | Siamese | 1.92 |
| beagle | Maine_Coon | 1.97 |
| havanese | wheaten_terrier | 1.99 |
| Bengal | english_cocker_spaniel | 2.05 |
| english_cocker_spaniel | miniature_pinscher | 2.05 |
| Birman | Siamese | 2.13 |
| miniature_pinscher | pomeranian | 2.15 |
| english_cocker_spaniel | havanese | 2.37 |
| Birman | British_Shorthair | 2.40 |
| leonberger | saint_bernard | 2.49 |
| english_cocker_spaniel | wheaten_terrier | 2.64 |
| Persian | pomeranian | 2.64 |

## 需要注意的细粒度组合（基于品种外观经验）

- american_pit_bull_terrier ↔ staffordshire_bull_terrier（同为短毛梗类，头部与体型接近）
- english_cocker_spaniel ↔ english_setter（同为长耳猎犬，毛色相似）
- British_Shorthair ↔ Russian_Blue / Persian（短毛猫，灰色系易混）
- Birman ↔ Ragdoll（长毛猫，重点色相似）
- Maine_Coon ↔ Persian（长毛猫，脸型与毛量接近）
- Abyssinian ↔ Egyptian_Mau（短毛猫，斑点与身形接近）
- pug ↔ shiba_inu（小型犬，面部褶皱与毛色在远距离易混）
- chihuahua ↔ miniature_pinscher（小型短毛犬）

本项目共 37 类：12 种猫 + 25 种狗；`species` 字段中 1=猫、2=狗。
