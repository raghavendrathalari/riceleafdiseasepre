# 4. Literature Survey
The survey below lists the works this project relies on. **Add the full citation details of the supplied IEEE paper and of any further papers from your project abstract**, and describe their reported datasets and results in your own words after reading them.

| Work | Relevance to this project |
| --- | --- |
| *Towards Sustainable Agriculture: A Novel Approach for Rice Leaf Disease Detection Using dCNN and Enhanced Dataset* (reference paper; add authors, venue, year) | Primary basis. Lightweight deep CNN (about 0.17 M parameters) for five rice diseases; evaluated with accuracy, precision, recall, F1 and confusion matrix; Grad-CAM interpretability; API/web/Android deployment. It has no Healthy class. |
| Mohanty, Hughes and Salathé, "Using Deep Learning for Image-Based Plant Disease Detection", *Frontiers in Plant Science*, 2016 | Early large-scale demonstration of CNNs for plant disease classification and of the gap between laboratory and field images. |
| Howard et al., "Searching for MobileNetV3", ICCV 2019 | Efficient mobile architecture used for transfer learning. |
| Tan and Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", ICML 2019 | Compound-scaled architecture (EfficientNetB0) used for transfer learning. |
| Chollet, "Xception: Deep Learning with Depthwise Separable Convolutions", CVPR 2017; Sandler et al., "MobileNetV2", CVPR 2018 | Depthwise-separable convolutions and residual/inverted-residual ideas behind RiceLeaf-LiteCNN. |
| He et al., "Deep Residual Learning for Image Recognition", CVPR 2016 | Residual connections. |
| Ioffe and Szegedy, "Batch Normalization", ICML 2015; Srivastava et al., "Dropout", JMLR 2014 | Regularisation and training stability. |
| Kingma and Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015 | Optimiser used for all models. |
| Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017 | Explainability method. |
| Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database", CVPR 2009 | Source of the pre-trained weights. |

**Observation.** Published rice-disease CNNs often report very high accuracy on curated datasets; results on new field images are usually lower. This project therefore reports only its own measured results and discusses dataset bias as a limitation.
