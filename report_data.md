# 实验数据汇总（Kaggle 自动生成）

## 一、各模型训练与测试结果

| 模型 | val top-1 | test top-1 | test top-5 | macro-F1 | 可训练参数 |
|---|---|---|---|---|---|
| v1 | 0.5516 | 0.4402 | 0.8209 | 0.4343 | 11195493/11195493 |
| v3 | 0.9538 | 0.9199 | 0.9910 | 0.9186 | 21679909/21679909 |
| v4_r8 | 0.9538 | 0.9365 | 0.9948 | 0.9354 | 161701/21841610 |

## 二、V2 线性探测

| 池化 | val top-1 | test top-1 | macro-F1 |
|---|---|---|---|
| cls | 0.9402 | 0.9250 | 0.9242 |
| mean | 0.9212 | 0.9133 | 0.9130 |

## 三、LoRA r 消融

| r | 可训练参数 | 占比 | 轮数 | best val top-1 |
|---|---|---|---|---|
| r4 | 87973 | 0.40% | 3 | 0.9239 |
| r8 | 161701 | 0.74% | 15 | 0.9538 |
| r16 | 309157 | 1.41% | 3 | 0.9239 |

## 四、猫狗大类判错率

- v1: 猫 594/1183=0.5021; 狗 1460/2486=0.5873
- v3: 猫 130/1183=0.1099; 狗 164/2486=0.0660
- v4_r8: 猫 105/1183=0.0888; 狗 128/2486=0.0515

## 五、错分清单（V4 r8，总错 233 张，展示前 13 张）

| 图片 | 真实 | 预测 | 置信度 | 类型 |
|---|---|---|---|---|
| Ragdoll_258.jpg | Ragdoll | pomeranian | 0.523 | 猫狗大类判错 |
| Persian_224.jpg | Persian | scottish_terrier | 0.267 | 猫狗大类判错 |
| Sphynx_211.jpg | Sphynx | chihuahua | 0.227 | 猫狗大类判错 |
| boxer_200.jpg | boxer | american_bulldog | 0.952 | 同类品种混淆 |
| american_pit_bull_terrier_2.jpg | american_pit_bull_terrier | staffordshire_bull_terrier | 0.945 | 同类品种混淆 |
| Ragdoll_35.jpg | Ragdoll | Birman | 0.933 | 同类品种混淆 |
| Maine_Coon_242.jpg | Maine_Coon | Bengal | 0.912 | 同类品种混淆 |
| staffordshire_bull_terrier_33.jpg | staffordshire_bull_terrier | american_bulldog | 0.896 | 同类品种混淆 |
| american_pit_bull_terrier_40.jpg | american_pit_bull_terrier | american_bulldog | 0.894 | 同类品种混淆 |
| Persian_71.jpg | Persian | Maine_Coon | 0.893 | 同类品种混淆 |
| american_bulldog_54.jpg | american_bulldog | boxer | 0.891 | 同类品种混淆 |
| Ragdoll_67.jpg | Ragdoll | Birman | 0.884 | 同类品种混淆 |
| Ragdoll_29.jpg | Ragdoll | Birman | 0.879 | 同类品种混淆 |