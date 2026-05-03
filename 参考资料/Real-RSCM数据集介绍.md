
**Real-RSCM** 是一个专门针对**遥感图像复制-移动伪造检测与问答（RSCMQA）**任务构建的高质量、高真实感数据集。它由中国海洋大学的研究团队提出，旨在解决现有数据集因自动生成而缺乏空间逻辑（如汽车出现在屋顶）和真实感的问题，为国防安全和土地资源监测提供更具实际应用价值的基准。

以下是该数据集的详细简介：

### 1. 基本概述

Real-RSCM（Real Remote Sensing Copy-Move）是一个包含 **10,000 张**高分辨率遥感图像（512×512像素）的精选数据集。它不仅仅是一个检测数据集，还结合了视觉问答（VQA），包含约 **17.3万** 个“图像-问题-答案”三元组,。

### 2. 核心特点：真实感与逻辑性

与以往通过随机算法生成的合成数据集不同，Real-RSCM 的最大特点在于**人工标注**与**高真实感**：

- **空间合理性 (Spatial Logic)**：所有篡改实例均经过人工筛选和放置，确保篡改对象出现在符合逻辑的位置（例如船只在水中，汽车在道路上），避免了违反物理常识的场景,。
- **高隐蔽性 (Concealment)**：篡改区域经过缩放、旋转等处理，且边缘融合自然，在视觉上难以察觉，极大地增加了检测难度,。
- **明确的语义**：数据集消除了以往研究中对象定义的模糊性（如区分固定翼飞机与直升机），确保了篡改对象语义清晰。

### 3. 数据构成

- **图像来源**：原始图像筛选自 WHU-Building, LoveDA, iSAID 等多个知名开源数据集，覆盖全球 **27 个以上**的不同地区。
- **样本分布**：包含 **8,620 张**复制-移动篡改图像和 **1,380 张**未篡改的真实图像（作为负样本）。
- **篡改对象**：涵盖 **7 类**显著地物目标：**汽车 (Car)、树木 (Tree)、船只 (Ship)、飞机 (Plane)、建筑 (Building)、道路 (Road)、农田 (Farmland)**,。

### 4. 问答体系

Real-RSCM 设计了 **14 类问题** 和 **51 种标准化回答**，旨在全面评估模型对篡改细节的理解能力,。问题分为三个层次：

1. **基础问题 (Basic Questions)**：询问图像是否被篡改（Q1）、篡改对象的具体类型（Q3, Q4）等。
2. **独立问题 (Independent Questions)**：关注源区域（Source）和篡改区域（Tampered Region）在图中的绝对位置（如左上、中间）及面积占比（Q5-Q10）。
3. **关联问题 (Related Questions)**：考察源区域与篡改区域之间的相对关系，包括相对方位、大小变化（变大/变小/相等）以及是否旋转（Q11-Q15）。

├── 🗂️ datasets/                        # 数据集（外部目录）
│   ├── image/                          # 原始图像
│   ├── source/                         # 源区域掩膜
│   ├── target/                         # 目标区域掩膜
│   ├── background/                     # 背景掩膜
│   ├── segmentation/                   # 分割掩膜
│   ├── JsonFiles/                      # JSON 标注文件
│   └── dinov3_features/                # ✨ 新增：DINOv3 特征缓存
│       ├── train/                      # 训练集特征
│       ├── val/                        # 验证集特征
│       └── test/                       # 测试集特征

根据文献《Copy-Move Forgery Detection and Question Answering for Remote Sensing Image》关于数据集构建的描述，这些文件夹分别存储了用于训练和评估 RSCMQA（及 Real-RSCM）模型的不同数据组件。

以下是它们各自的含义及区别：

### 1. `image/` (RGB 图像数据)

- **含义**：这是包含视觉信息的彩色遥感图像文件。
- **区别**：它是模型的**输入端**（Input），包含了红绿蓝（RGB）三个通道的像素值。
- **内容说明**：在 RSCMQA 任务中，这通常指的是经过处理的**篡改后图像（Tampered Image）**（尽管您标注为“原始图像”，但在检测任务的文件结构中，`image` 文件夹通常存放待检测的输入图像）。文献指出，每个篡改实例都会提供一张分辨率为 512×512 的图像，其中包含了被复制和粘贴的对象。

### 2. `source/` (源区域掩膜 - Source Region Mask)

- **含义**：这是二值掩膜（Binary Mask），仅标记图像中被**复制**的原始区域。
- **区别**：代表“**真**”的区域。这是复制-移动伪造的**起点**。该区域的像素是图像中原本就存在的真实物体，但被用作了伪造的素材。
- **视觉特征**：在掩膜图像中，只有源物体所在的区域是白色（或高亮），其他区域（包括背景和篡改区域）都是黑色。

### 3. `target/` (目标/篡改区域掩膜 - Tampering Region Mask)

- **含义**：这是二值掩膜，仅标记图像中被**粘贴**的区域。在文献中通常称为 "Tampering Region"。
- **区别**：代表“**假**”的区域。这是复制-移动伪造的**终点**。该区域的像素是从源区域复制并经过可能的旋转、缩放后粘贴过来的。
- **重要性**：这是伪造检测任务最核心的检测目标，因为这部分区域破坏了图像的真实性。

### 4. `segmentation/` (分割掩膜 - Segmentation Mask)

- **含义**：这是二值掩膜，标记了图像中涉及伪造的**所有对象实例**。
- **区别**：它是源区域和目标区域的**合集（Union）**。
- **逻辑关系**：`segmentation` = `source` + `target`。它不区分哪个是源、哪个是目标，而是告诉模型“这两个（或多个）物体长得一样，属于同一个语义概念”。
- **用途**：用于辅助模型识别出图中相似的物体对，或者用于回答关于“对象类型”的问题（如 Q3, Q4）。

### 5. `background/` (背景掩膜 - Background Mask)

- **含义**：标记图像中不属于源区域也不属于篡改区域的部分。
- **区别**：它是前景（Source + Target）的**补集**。
- **逻辑关系**：`background` = 1 - `segmentation`。
- **用途**：在像素级分类（分割）任务中，用于定义“负样本”像素，即模型不应关注的无关区域（如水面、草地等非篡改主体区域）。

### 总结对照表

| 文件夹            | 数据类型 | 语义含义         | 逻辑关系           | 作用                         |
| ----------------- | -------- | ---------------- | ------------------ | ---------------------------- |
| **image/**        | RGB 图像 | 视觉输入         | N/A                | 模型的视觉输入数据           |
| **source/**       | 二值掩膜 | **原始**物体位置 | 复制的起点         | 告诉模型哪个是“原本就在这的” |
| **target/**       | 二值掩膜 | **伪造**物体位置 | 粘贴的终点         | 告诉模型哪个是“P上去的”      |
| **segmentation/** | 二值掩膜 | **所有**相关物体 | Source ∪ Target    | 辅助定位所有相似物体         |
| **background/**   | 二值掩膜 | 背景区域         | All - Segmentation | 排除无关区域的干扰           |

文献中的图 3 (Figure 3) 直观地展示了这些掩膜的区别：Original Image 展示了地貌，Segmentation 圈出了两个相似物体，Source Region 仅圈出其中一个，Tampering Region 仅圈出另一个。



针对您关注的 **Real-RSCM** 数据集，根据文献 和 的描述，该数据集包含 **14 类问题** 和 **51 种答案类别**。

与扩展数据集（RS-TQA）不同，**Real-RSCM 不包含关于“篡改类型”（即区分模糊/复制移动）的提问（Q2）**，因为它专注于高真实感的“复制-移动”（Copy-Move）篡改场景。

以下是 Real-RSCM 数据集中包含的 **14 个具体问题及其对应的回答类别**，整理自文献中的图 4(c)：

\1. 基础问题 (Basic Questions)

主要关注图像是否被篡改以及篡改对象的语义类别。

• **Q1: Has this image been manipulated? (这张图被篡改了吗？)**

  ◦ 回答: `Yes`, `No`

• **Q2: What types of objects have been tampered with? (被篡改的对象是什么类型？)**

  ◦ 回答: `Car` (汽车), `Tree` (树木), `Ship` (船只), `Plane` (飞机), `Building` (建筑), `Road` (道路), `Farmland` (农田)

• **Q3: Is the tampered object a {Object}? (被篡改的对象是{某某}吗？)**

  ◦ 回答: `Yes`, `No`

\2. 独立问题 (Independent Questions)

主要关注源区域和篡改区域在图像中的绝对位置及占比。

• **Q4: Where is the source domain in the image? (源区域在图像的哪里？)**

  ◦ 回答: `Upper Left` (左上), `Upper` (上), `Upper Right` (右上), `Left` (左), `Middle` (中), `Right` (右), `Lower Left` (左下), `Lower` (下), `Lower Right` (右下)

• **Q5: Is the source region in the {Position} side of the image? (源区域在图像的{某方位}吗？)**

  ◦ 回答: `Yes`, `No`

• **Q6: Where is the tampered domain in the image? (篡改区域在图像的哪里？)**

  ◦ 回答: `Upper Left`, `Upper`, `Upper Right`, `Left`, `Middle`, `Right`, `Lower Left`, `Lower`, `Lower Right`

• **Q7: Is the tampered region in the {Position} of the image? (篡改区域在图像的{某方位}吗？)**

  ◦ 回答: `Yes`, `No`

• **Q8: How much of the image does the tampered region occupy? (篡改区域占据图像的多少？)**

  ◦ 回答: `Less than One Percent` (小于1%), `One to Five Percent` (1%到5%), `More than Five Percent` (大于5%)

• **Q9: Does the tampered region occupy {Percentage} of the image? (篡改区域占据图像的{某比例}吗？)**

  ◦ 回答: `Yes`, `No`

\3. 关联问题 (Related Questions)

主要关注源区域与篡改区域之间的空间关系、大小变化及旋转情况。

• **Q10: Where is the tampered region relative to source region? (篡改区域相对于源区域在哪里？)**

  ◦ 回答: `Upper side` (上方), `Lower side` (下方), `Left side` (左侧), `Right side` (右侧)

• **Q11: Is the tampering region on the {Relative Position} of the source region? (篡改区域在源区域的{某侧}吗？)**

  ◦ 回答: `Yes`, `No`

• **Q12: How does the size of the tampered region change? (篡改区域的大小如何变化？)**

  ◦ 回答: `Bigger` (变大), `Equal` (相等), `Smaller` (变小)

• **Q13: Is the tampered region {Size Change} than the source region? (篡改区域比源区域{更...}吗？)**

  ◦ 回答: `Yes`, `No`

• **Q14: Whether the tampered domain has been rotated? (篡改区域是否被旋转？)**

  ◦ 回答: `Yes`, `No`

**总结 Real-RSCM 的特点：** Real-RSCM 数据集的所有篡改实例均为**人工标注**，确保了空间合理性和隐蔽性，旨在模拟真实世界中难以察觉的篡改场景。它包含上述 **14 个问题**（去除了 RS-TQA 中的 Q2），总共覆盖 **51 个具体的回答类别**（2+7+2+9+2+9+2+3+2+4+2+3+2+2 = 51）。