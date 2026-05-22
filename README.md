![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4b649abba92a47908fb724ed95bbd910.png)
针对变电站设备目标检测数据集，使用YOLOv8模型进行训练和评估。数据集包含7539张图像，共有213566个带标注的物体，并且已经用YOLO格式进行了标注。数据集中共识别出了15类不同的变电站设备。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/102578a0798946afb4b7990820e8d184.png)
变电站设备目标检测数据集，含 7539 张变电站的图像，其中有 213566 个带标注的物体，yolo格式标注，9GB数据量。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b50719091c4647069223e1f78945be25.png)


这些图像是通过不同的相机拍摄获取，包括手机相机、全景航空相机，FLIR相机，AGV等，涵盖白天，夜晚，夜晚灯光等不同照明条件。在这个数据集中总共识别出了 15 类物体。以下是这些类别及其实例数量：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7d5abebed68b406e9633a0870ede89b7.png)

开放式刀闸隔离开关：1117 个
闭合式刀闸隔离开关：26068 个
开放式串联隔离开关：4263 个
闭合式串联隔离开关：5402 个
断路器：4803 个
熔断器隔离开关：1925 个
玻璃盘式绝缘子：13803 个
瓷质针式绝缘子：114578 个
消音器：8128 个
避雷器：8788 个
重合器：8059 个
电力变压器：2391 个
电流互感器：9293 个
电压互感器：2904 个
三极隔离开关：2044 个

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5b366c03140948a28ff2e6d1576c243b.png)
### 1. 环境准备

首先，确保你已经安装了必要的库和工具。你可以使用以下命令安装所需的库：

```bash
pip install torch torchvision
pip install numpy
pip install pandas
pip install matplotlib
pip install opencv-python
pip install pyyaml
pip install ultralytics
```

### 2. 数据集准备

假设你的数据集目录结构如下：

```
substation_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── substation.yaml
```

每个图像文件和对应的标签文件都以相同的文件名命名，例如 `0001.jpg` 和 `0001.txt`。

### 3. 创建数据集配置文件

你已经有一个 `substation.yaml` 文件，内容如下：

```yaml
train: ../substation_dataset/images/train
val: ../substation_dataset/images/val
test: ../substation_dataset/images/test

nc: 15
names: [
    'Open Disconnector',
    'Closed Disconnector',
    'Open Series Disconnector',
    'Closed Series Disconnector',
    'Circuit Breaker',
    'Fused Disconnector',
    'Glass Insulator',
    'Porcelain Pin Insulator',
    'Silencer',
    'Lightning Arrester',
    'Recloser',
    'Power Transformer',
    'Current Transformer',
    'Voltage Transformer',
    'Three-pole Disconnector'
]
```

### 4. 安装YOLOv8

克隆YOLOv8仓库并安装依赖项：

```bash
git clone https://github.com/ultralytics/ultralytics
cd ultralytics
pip install -e .
```

### 5. 训练模型

使用YOLOv8的训练脚本进行训练。确保你已经在 `substation.yaml` 中指定了正确的路径。

```bash
yolo task=detect mode=train model=yolov8n.yaml data=substation.yaml epochs=100 imgsz=640 batch=16
```

- `epochs=100`：设置训练轮数。
- `imgsz=640`：设置输入图像大小。
- `batch=16`：设置批量大小。根据你的GPU内存大小调整这个值。

### 6. 评估模型

训练完成后，可以使用YOLOv8的评估脚本来评估模型在验证集上的性能。

```bash
yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=substation.yaml
```

### 7. 测试模型

为了评估模型在测试集上的性能，可以使用以下命令：

```bash
yolo task=detect mode=test model=runs/detect/train/weights/best.pt data=substation.yaml
```

### 8. 可视化预测结果

使用以下Python代码来可视化模型的预测结果。

```python
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 加载模型
model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/detect/train/weights/best.pt')

# 读取图像
image_path = 'substation_dataset/images/test/0001.jpg'
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 进行预测
results = model(image)

# 绘制预测结果
results.print()
results.show()
```

### 9. 模型优化

为了进一步优化模型，可以尝试以下方法：

- **调整超参数**：使用不同的学习率、批量大小、权重衰减等。
- **使用预训练模型**：使用预训练的YOLOv8模型作为初始化权重。
- **增加数据量**：通过数据增强或收集更多数据来增加训练集的多样性。
- **模型融合**：使用多个模型进行集成学习，提高预测的准确性。
- **更复杂的网络结构**：尝试使用更大的YOLOv8模型，如 `yolov8s`, `yolov8m`, `yolov8l`, `yolov8x`。
- **数据增强**：使用数据增强技术，如旋转、缩放、翻转等，以增加模型的鲁棒性。
- **类别平衡**：如果某些类别的样本数量不平衡，可以使用类别平衡技术，如过采样或欠采样。

### 10. 数据增强

使用 `albumentations` 库进行数据增强，以提高模型的泛化能力。

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose([
    A.Resize(640, 640),  # 根据需要调整尺寸
    A.Rotate(limit=35, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Normalize(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        max_pixel_value=255.0,
    ),
    ToTensorV2(),
])
```

### 11. 自定义数据加载器

创建自定义的数据加载器来读取图像和标签。

```python
import os
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader

class SubstationDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        label_path = os.path.join(self.label_dir, self.images[idx].replace('.jpg', '.txt'))
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        with open(label_path, 'r') as f:
            labels = [list(map(float, line.strip().split())) for line in f.readlines()]
        
        if self.transform is not None:
            transformed = self.transform(image=image, bboxes=labels)
            image = transformed['image']
            labels = transformed['bboxes']

        return image, labels
```

### 12. 训练代码

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# 超参数
batch_size = 16
num_epochs = 50
learning_rate = 0.001

# 数据加载器
train_dataset = SubstationDataset(train_image_dir, train_label_dir, transform=transform)
val_dataset = SubstationDataset(val_image_dir, val_label_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

# 模型
model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov8n.yaml')
model.to(device)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# TensorBoard
writer = SummaryWriter('runs/substation_detection')

# 训练循环
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for i, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
    
    avg_train_loss = running_loss / len(train_loader)
    writer.add_scalar('Training Loss', avg_train_loss, epoch)

    # 验证
    model.eval()
    with torch.no_grad():
        running_val_loss = 0.0
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item()
        
        avg_val_loss = running_val_loss / len(val_loader)
        writer.add_scalar('Validation Loss', avg_val_loss, epoch)

    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')

# 保存模型
torch.save(model.state_dict(), 'yolov8_substation.pth')
```

### 13. 总结

通过以上步骤，你可以成功地使用YOLOv8模型对变电站设备目标检测的数据集进行训练、评估和可视化。如果你有任何问题或需要进一步的帮助，请随时告诉我。希望这些信息对你有帮助！

### 14. 额外建议

- **多尺度训练**：由于数据集中的图像来自不同类型的相机，可能具有不同的分辨率和视角，可以考虑使用多尺度训练来提高模型的鲁棒性。
- **迁移学习**：如果数据集中的某些类别与现有公开数据集中的类别相似，可以考虑使用这些公开数据集进行预训练，然后再在你的数据集上进行微调。
- **模型压缩**：如果最终模型需要部署到资源受限的设备上，可以考虑使用模型压缩技术，如剪枝、量化等，来减小模型的大小和计算需求。


