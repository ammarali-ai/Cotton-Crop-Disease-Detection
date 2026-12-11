"""IEEE-style reference list. Every entry has a DOI or an official URL."""
REFS = [
    ("bishshash2024", 'P. Bishshash, A. S. Nirob, H. Shikder, A. H. Sarower, T. Bhuiyan, and S. R. H. Noori, "A comprehensive cotton leaf disease dataset for enhanced detection and classification," Data in Brief, vol. 57, Art. no. 110913, 2024, doi: 10.1016/j.dib.2024.110913.'),
    ("sarcld", 'P. Bishshash, M. A. S. Nirob, M. H. Shikder, and A. H. Sarower, "SAR-CLD-2024: A comprehensive dataset for cotton leaf disease detection," Mendeley Data, V2, 2024, doi: 10.17632/b3jy2p6k8w.2.'),
    ("agml", 'Project AgML, "cotton_leaf_disease_classification_bangladesh_2" (raw configuration), Hugging Face Datasets. [Online]. Available: https://huggingface.co/datasets/Project-AgML/cotton_leaf_disease_classification_bangladesh_2'),
    ("mohanty", 'S. P. Mohanty, D. P. Hughes, and M. Salathé, "Using deep learning for image-based plant disease detection," Frontiers in Plant Science, vol. 7, Art. no. 1419, 2016, doi: 10.3389/fpls.2016.01419.'),
    ("ferentinos", 'K. P. Ferentinos, "Deep learning models for plant disease detection and diagnosis," Computers and Electronics in Agriculture, vol. 145, pp. 311–318, 2018, doi: 10.1016/j.compag.2018.01.009.'),
    ("kamilaris", 'A. Kamilaris and F. X. Prenafeta-Boldú, "Deep learning in agriculture: A survey," Computers and Electronics in Agriculture, vol. 147, pp. 70–90, 2018. [Online]. Available: https://arxiv.org/abs/1807.11809'),
    ("noyan", 'M. G. Noyan, "Uncovering bias in the PlantVillage dataset," arXiv:2206.04374, 2022. [Online]. Available: https://arxiv.org/abs/2206.04374'),
    ("kapoor", 'S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," Patterns, vol. 4, no. 9, Art. no. 100804, 2023. [Online]. Available: https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/'),
    ("tan", 'M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in Proc. 36th Int. Conf. Machine Learning (ICML), PMLR vol. 97, 2019, pp. 6105–6114. [Online]. Available: https://proceedings.mlr.press/v97/tan19a.html'),
    ("liu", 'Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, "A ConvNet for the 2020s," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2022, pp. 11976–11986. [Online]. Available: https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html'),
    ("deng", 'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in Proc. IEEE CVPR, 2009, pp. 248–255, doi: 10.1109/CVPR.2009.5206848.'),
    ("he", 'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE CVPR, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.'),
    ("cortes", 'C. Cortes and V. Vapnik, "Support-vector networks," Machine Learning, vol. 20, no. 3, pp. 273–297, 1995, doi: 10.1007/BF00994018.'),
    ("breiman", 'L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.'),
    ("dalal", 'N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in Proc. IEEE CVPR, 2005, pp. 886–893, doi: 10.1109/CVPR.2005.177.'),
    ("ojala", 'T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," IEEE Trans. Pattern Analysis and Machine Intelligence, vol. 24, no. 7, pp. 971–987, 2002, doi: 10.1109/TPAMI.2002.1017623.'),
    ("rublee", 'E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An efficient alternative to SIFT or SURF," in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2011, pp. 2564–2571, doi: 10.1109/ICCV.2011.6126544.'),
    ("fischler", 'M. A. Fischler and R. C. Bolles, "Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography," Communications of the ACM, vol. 24, no. 6, pp. 381–395, 1981, doi: 10.1145/358669.358692.'),
    ("lowe", 'D. G. Lowe, "Distinctive image features from scale-invariant keypoints," International Journal of Computer Vision, vol. 60, no. 2, pp. 91–110, 2004, doi: 10.1023/B:VISI.0000029664.99615.94.'),
    ("loshchilov", 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. Int. Conf. Learning Representations (ICLR), 2019. [Online]. Available: https://arxiv.org/abs/1711.05101'),
    ("smith", 'L. N. Smith and N. Topin, "Super-convergence: Very fast training of neural networks using large learning rates," arXiv:1708.07120, 2017. [Online]. Available: https://arxiv.org/abs/1708.07120'),
    ("szegedy", 'C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in Proc. IEEE CVPR, 2016, pp. 2818–2826, doi: 10.1109/CVPR.2016.308.'),
    ("efron", 'B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993, doi: 10.1007/978-1-4899-4541-9.'),
    ("sklearn", 'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011. [Online]. Available: https://jmlr.org/papers/v12/pedregosa11a.html'),
    ("pytorch", 'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in Advances in Neural Information Processing Systems 32 (NeurIPS), 2019. [Online]. Available: https://arxiv.org/abs/1912.01703'),
    ("timm", 'R. Wightman, "PyTorch Image Models (timm)," GitHub repository, 2019, doi: 10.5281/zenodo.4414861. [Online]. Available: https://github.com/huggingface/pytorch-image-models'),
    ("opencv", 'G. Bradski, "The OpenCV Library," Dr. Dobb\'s Journal of Software Tools, 2000. [Online]. Available: https://opencv.org/'),
    ("imagehash", 'J. Buchner, "ImageHash: A Python perceptual image hashing module," GitHub repository. [Online]. Available: https://github.com/JohannesBuchner/imagehash'),
]
KEYS = [k for k, _ in REFS]


def cite(*keys):
    return "[" + ", ".join(str(n) for n in sorted(KEYS.index(k) + 1 for k in keys)) + "]"
