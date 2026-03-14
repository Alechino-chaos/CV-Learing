#### The key insights for "Advanced label assignment"：
 - **loss/quality aware:** classify and regression
 - **center prior:** close to the centor first
 - **dynamic number of positive anchors:** dynamic allocation
 - **global view:** global optimum


> [! Warning] Why select OTA?
> - Sinkhorn-Knopp algorithm **brings %25 extra training time**.To optimize the performance, we can simplify it to dynamic **top-k** strategy.
> - **Attention:** value $k$ varies from different gt.That's why OTA can adaptively allocate positive samples based on the size and complexity.

#### The cost between gt (Ground Truth) $g_{i}$ and prediction $p_{j}$ is calculated as:
$$c_{ij} = L_{ij}^{cls} + \lambda L_{ij}^{reg}
$$

**公式变量解析**
- $c_{ij}$: The total cost of assigning the j.th anchor to the i.th GT
-  $L_{ij}^{cls}$: Classification Loss
- $L_{ij}^{reg}$: Regression Loss
- $\lambda$: Weight coefficient
