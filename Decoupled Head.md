### Unified Input: (compared with Coupled Head)
- Both heads receive their input from the **FPN (Feature Pyramid Network)**
- Three scales (P3, P4, P5) correspond to the channel (256, 512, 1024)

> [!summary] **How to realize**
>- **Dimention Reduction: ** use $1 \times 1$ convolution to compress the varing FPN channels down to a unified 256 channels （$H \times W \times 256$）
>- **Dual-Branch Extraction: ** the reduced feature map branches into two parallel pathways, each  utilizes two consecutive $3 \times 3$ convolutional layers
>- **Independent Prediction: ** the top branch uses a final $1 \times 1$ convolution to output $H \times W \times C$ (where C is the number of classes) purely for class probabilities, while the bottom branch will splits again, one for **Regression** and the other for **loU**. 
> 

### 🔔Anchor-free Reflection
Notice the complete absence of the `#anchor` multiplier in the YOLOX output dimensions. Each grid cell predicts exactly one target, perfectly illustrating its anchor-free mechanism.



