# NavAssistAI-for-Blind-People
**AI-powered localization and navigation system for visually impaired people using semantic segmentation.

---

##Overview
Visually impaired individuals face significant challenges in navigating unfamiliar environments. My system uses DeepLabV3 for high resolution semantic segmentation combined with step counting algorithms to track movement, estimate position, and provide real time auditory guidance through smart glasses or in ear devices.

---

##Key Features:
- Real time obstacle detection and localization
- Semantic segmentation of the environment into meaningful regions
- Step counting for accurate position tracking
- Auditory navigation cues via bone-conduction or in-ear devices
- Hardware integration with Jetson Nano and ZED Mini

---

## Demo Video
Watch the full system demo on YouTube:  
https://[https://youtube.com/shorts/Lp8ukuY090X0?si=4ymODOU-ZtSbExsy](https://youtube.com/shorts/Lp8ukuY09X0?si=4ymODOU-ZtSbExsy)


##System Architecture: 
Image input → DeepLabV3 Semantic Segmentation → Step Counting → Accuracy Evaluation → Audio/Visual Feedback → Navigation Guidance

---

###Highlights:
- DeepLabV3 + Atrous Spatial Pyramid Pooling (ASPP) for multi-scale obstacle detection  
- Step estimation to track user movement  
- Pyttsx3-based audio instructions for guidance  

##Results & Evaluation

###Metrics:
| Model | Pixel Accuracy | mIoU | Inference Time |
|-------|---------------|------|----------------|
| FCN (ResNet-101) | 88.69% | 66.23 | 30 min |
| DeepLabV3 (ResNet-101) | 84.36% | 58.14 | 35 min |

**Observations**

- FCN showed the best overall performance, with high pixel accuracy and robust segmentation.  
- DeepLabV3 excelled in multi-scale context awareness, useful for dynamic navigation.

---

##Tech Stack
- Programming Languages: Python  
- Frameworks & Libraries: PyTorch, OpenCV, NumPy, Matplotlib  
- Hardware: Jetson Nano, ZED Mini  
- Algorithms: DeepLabV3, FCN, Step Estimation, Semantic Segmentation

---

##Usage Instructions
1. Clone the repository: bash git clone https://github.com/<your-username>/<repo-name>.git
2. Install dependencies: pip install -r requirements.txt
3. Run the navigation system: python src/main.py

---

##Repository Sturcture:
Localization-Navigation-Blind/
│
├── README.md           # Project overview and instructions
├── src/                # Source code
├── demos/              # Demo videos & images
├── notebooks/          # Experiment notebooks
├── docs/               # Full project report & diagrams
├── data/               # Sample datasets
├── requirements.txt    # Python dependencies
└── LICENSE             # MIT License

---

##Future Work
1. Optimize latency & hardware efficiency (pruning, quantization)
2. Explore transformer-based segmentation models (SegFormer, Mask2Former)
3. Expand datasets to real-world urban environments
4. Integrate stereo/depth cameras for better obstacle localization
5. Improve step estimation with IMU + visual odometry

---

##Contact
Ved Patel
Email: pved2038@gmail.com
---

##References
Chen, L.-C., et al., 2017. DeepLab: Semantic image segmentation with deep convolutional nets. IEEE TPAMI.
Huang, C., et al., 2020. Step counting and indoor navigation for visually impaired. J Ambient Intell Smart Environ.
Alam, M.M., et al., 2024. Outdoor navigation for visually impaired people using YOLOv5. Springer.
Long, J., et al., 2015. Fully convolutional networks for semantic segmentation. CVPR.
Chollet, F., 2018. Deep Learning with Python, 2nd ed.



