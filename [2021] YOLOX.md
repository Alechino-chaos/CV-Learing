
* **📝 Original Paper:** [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/abs/2107.08430) * *Authors: Zheng Ge, Songtao Liu, Feng Wang, Zeming Li, Jian Sun (Megvii Technology)* * 
* **💻 Official Codebase:** [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) * *License: Apache License 2.0* * 
* **🖼️ Image Citations:** Architecture diagrams (e.g., the Decoupled Head comparison) used in this note are sourced directly from the original YOLOX paper. All copyrights belong to the original authors. They are used here strictly for academic discussion and educational illustration (Fair Use). * 
* **👨‍💻 Code Notice:** Some code snippets provided in this note (such as the prediction head architecture) are **simplified pseudo-code** extracted to highlight core logic. For actual model training or industrial deployment, please rigorously refer to the complete source code in the official GitHub repository.
## 💡 Summary
YOLOX switches the YOLO series to an **[[Anchor-free]]** architecture and introduces a **[[Decoupled Head]]** along with an advanced label assignment strategy, **[[SimOTA]]**, surpassing YOLOv3/v4/v5 in both speed and accuracy.

## 🔑 Contributions
1. **Input**: Utilized Strong Data Augmentation, such as **Mosaic** and **MixUp**. 
2. **Baseline**: Used YOLOv3-SPP (DarkNet53) as the baseline model.
3. **Network Head**: Separated the classification and regression tasks using a **[[Decoupled Head]]**. 
4. **Label Assignment**: Proposed **[[SimOTA]]**, a dynamic matching algorithm that requires no manual hyperparameter tuning.

## 📈 YOLOX Roadmap (Ablation Study)

> [!abstract] Core Takeaway
> YOLOX is not a completely new architecture built from scratch. Instead, it uses YOLOv3 (Darknet53) as a baseline and incrementally stacks recent "best practices" in object detection, ultimately achieving a breakthrough in both accuracy and speed.

Here is the step-by-step performance boost (following the table's order):

![](images/Pasted%20image%2020260312211510.png)


1. **Baseline (38.5 AP)**: The standard YOLOv3 architecture.
2. **+ Decoupled Head (+1.1 AP)**: Introducing the decoupled head slightly trades off speed, but it significantly improves accuracy and accelerates model convergence.
3. **+ Strong Augmentation (+2.4 AP)**: Utilizing `[[Mosaic]]` and `[[MixUp]]` data augmentation yields massive gains.
4. **+ Anchor-free (+0.9 AP)**: Switching to an anchor-free design. **Key Insight:** This not only boosts accuracy but also **reduces GFLOPs and increases FPS** by eliminating the complex anchor mechanism.
5. **+ Multi positives (+2.1 AP)**: Introducing center sampling to assign multiple positive samples instead of just one.
6. **+ SimOTA (+2.3 AP)**: Implementing the advanced dynamic label assignment strategy. This is the core innovation that pushes the AP directly to **47.3%**.

> [!warning] Pitfall: NMS Free
> The authors also experimented with an entirely `[[NMS-free]]` (Non-Maximum Suppression) design, but the AP dropped by 0.8% and latency increased. This suggests that completely abandoning NMS within this specific CNN architecture is not yet optimal.

### 🤔 My Thoughts / Questions 
- Compared to traditional **[[IoU]]** matching, why exactly does SimOTA accelerate convergence?
- In the code implementation, how do the feature map dimensions change within the Decoupled Head? 
  Maybe like this: 
```python
# Classification Branch 
self.cls_convs = nn.Sequential( 
	nn.Conv2d(256, 256, kernel_size=3, padding=1),
	nn.BatchNorm2d(256), nn.SiLU
	(), 
	nn.Conv2d(256, 256, kernel_size=3, padding=1),
	nn.BatchNorm2d(256), nn.SiLU() 
) 
# Regression Branch 
self.reg_convs = nn.Sequential( 
	nn.Conv2d(256, 256, kernel_size=3, padding=1),
	nn.BatchNorm2d(256), nn.SiLU(), 
	nn.Conv2d(256, 256, kernel_size=3, padding=1), 
	nn.BatchNorm2d(256), nn.SiLU() 
)
# Independent Prediction Layers
	self.cls_preds = nn.Conv2d(256, self.num_classes, kernel_size=1) # Class predictions 
	self.reg_preds = nn.Conv2d(256, 4, kernel_size=1) # BBox coordinates (x,y,w,h) 
	self.obj_preds = nn.Conv2d(256, 1, kernel_size=1) # Objectness score
```