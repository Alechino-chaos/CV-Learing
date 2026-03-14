#### Known problem about anchor machanism:
- conduct clustering analysis to determine a set of optimal anchors before training
- increases the complexity

>[!info] How to switch YOLO to an anchor-free manner
> - Reduce the predictions for each lozation from 3 to 1
> - Make them directly predict four values (height, width, center point ($\Delta x$, $\Delta y$))
> - Designate the FPN level for each object

