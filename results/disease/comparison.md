Stratified split: 701 train / 150 val / 151 test images. Test accuracy and macro F1 are on the held-out test set.

| Model | Test accuracy | Macro F1 | Val accuracy | Train accuracy | Params | CPU ms/image | TFLite MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| lightweight_cnn | 39.74% | 0.190 | 39.33% | 85.31% | 143,299 | 87.6 | 0.19 |
| mobilenet_v2 | 92.72% | 0.919 | 92.67% | 93.01% | 2,261,827 | 148.0 | 2.53 |
| nasnet_mobile | 92.05% | 0.912 | 95.33% | 93.72% | 4,272,887 | 195.6 | 5.07 |

Test-set confusion matrices (rows = actual healthy / insect_damage / yellow_vein_mosaic, columns = predicted in the same order):

- lightweight_cnn: [[0, 36, 0], [0, 60, 0], [0, 55, 0]]
- mobilenet_v2: [[31, 5, 0], [6, 54, 0], [0, 0, 55]]
- nasnet_mobile: [[31, 5, 0], [7, 53, 0], [0, 0, 55]]

Google Colab, T4 GPU, `python -m disease.train --epochs 40`, 5 December 2026.

After the BatchNorm / learning-rate fix (commit after c6297fb), lightweight_cnn retrained locally on CPU for 15 epochs on the same split: test accuracy 88.74%, macro F1 0.881, val accuracy 90.67%, train accuracy 92.44%, confusion [[30, 6, 0], [7, 51, 2], [0, 2, 53]].
