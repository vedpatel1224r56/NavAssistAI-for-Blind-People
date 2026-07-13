# NavAssistAI — Navigation Assistant for Visually Impaired People

**Real-time semantic segmentation and auditory navigation guidance on edge hardware (NVIDIA Jetson Nano). University of Essex final-year dissertation, awarded First Class.**

---

## Overview

Visually impaired individuals face significant challenges navigating unfamiliar environments. This system uses DeepLabV3 semantic segmentation combined with step-counting algorithms to track movement, estimate position, and provide real-time auditory guidance through bone-conduction or in-ear devices — running fully on-device on a Jetson Nano with a ZED Mini stereo camera.

## Key Features

- Real-time obstacle detection and localization
- Semantic segmentation of the environment into meaningful regions
- Comparative evaluation of segmentation architectures (FCN, DeepLabV3, U-Net)
- Step counting for accurate position tracking
- Auditory navigation cues (pyttsx3 text-to-speech)
- Hardware integration: NVIDIA Jetson Nano + ZED Mini

## Demo Video

Watch the full system demo on YouTube: https://youtube.com/shorts/Lp8ukuY09X0

## System Architecture

Image input → DeepLabV3 semantic segmentation → Obstacle localization → Step-count position estimation → Audio instruction generation → Navigation guidance

**Highlights**

- DeepLabV3 + Atrous Spatial Pyramid Pooling (ASPP) for multi-scale obstacle detection
- Step estimation to track user movement
- pyttsx3-based audio instructions for guidance

## Results & Evaluation

Segmentation model comparison (trained and evaluated on [DATASET NAME]):

| Model | Pixel Accuracy | mIoU | Training Time |
|-------|---------------|------|---------------|
| FCN (ResNet-101) | 88.69% | 66.23 | ~30 min |
| DeepLabV3 (ResNet-101) | 84.36% | 58.14 | ~35 min |

End-to-end system evaluation: navigation instruction accuracy of approximately [X]% under controlled test conditions (raw logs in `instruction_accuracy_log.txt`).

**Observations**

- FCN showed the best overall segmentation performance, with high pixel accuracy and robust segmentation.
- DeepLabV3 excelled in multi-scale context awareness, useful for dynamic navigation.

## Repository Contents

| File | Purpose |
|------|---------|
| `Main.py`, `FinalMl.py` | Main navigation system: segmentation → instruction pipeline |
| `training code.py` | Model training |
| `Deeplabv3Testing.py`, `FCNTesting.py` | Model inference testing |
| `PixelADeeplabv3-ML.py`, `PixelAFCN-ML.py`, `PixelAUNet-ML.py` | Pixel-accuracy evaluation per architecture |
| `mIoUDeeplabv3-ML.py`, `mIoUFCN-ML.py` | mIoU evaluation |
| `instruction_accuracy_log.txt` | End-to-end instruction accuracy logs |
| `Report 3.pdf` | Full dissertation report |

## Usage

```bash
git clone https://github.com/vedpatel1224r56/NavAssistAI-for-Blind-People.git
cd NavAssistAI-for-Blind-People
pip install -r requirements.txt
python Main.py
```

## Tech Stack

Python · PyTorch · OpenCV · NumPy · Matplotlib · pyttsx3 · NVIDIA Jetson Nano · ZED Mini

## Future Work

1. Optimize latency & hardware efficiency (pruning, quantization)
2. Explore transformer-based segmentation models (SegFormer, Mask2Former)
3. Expand datasets to real-world urban environments
4. Integrate stereo/depth cameras for better obstacle localization
5. Improve step estimation with IMU + visual odometry

## References

- Chen, L.-C., et al., 2017. DeepLab: Semantic image segmentation with deep convolutional nets. *IEEE TPAMI*.
- Long, J., et al., 2015. Fully convolutional networks for semantic segmentation. *CVPR*.
- Huang, C., et al., 2020. Step counting and indoor navigation for visually impaired. *J Ambient Intell Smart Environ*.
- Alam, M.M., et al., 2024. Outdoor navigation for visually impaired people using YOLOv5. *Springer*.
- Chollet, F., 2018. *Deep Learning with Python*, 2nd ed.

## Contact

Ved Patel · pved2038@gmail.com · [LinkedIn](https://linkedin.com/in/ved-patel-75b412253)

## License

MIT
