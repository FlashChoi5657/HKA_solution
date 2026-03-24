from ultralytics import YOLO

def main():
    # 모델 로드
    model = YOLO("pretrained_weights/yolov12m-seg.pt")  # load a pretrained model (recommended for training)
    # 실험 설정 리스트
    augment_configs = [
        {"hsv_v": 0.2, "mosaic": 0.0, "mixup": 0.0},  # 3
        {"hsv_v": 0.2, "mosaic": 0.0, "mixup": 0.0},  # 3
        {"hsv_v": 0.2, "mosaic": 0.1, "mixup": 0.1},  # 6
    ]

    # 반복 학습 (각 설정에 대해)
    for idx, aug in enumerate(augment_configs, start=1):
        model.train(
            data="pelvic_seg.yaml",
            epochs=100,
            imgsz=640,
            project="YOLO12m_seg",
            name=f"aug{idx}_100epochs",
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=aug["hsv_v"],
            scale=0.1,
            fliplr=0.0,
            mosaic=aug["mosaic"],
            mixup=aug["mixup"],
            erasing=0.2,
            device="0, 1",
            batch=90, # large==90
            save_period=20,
            pretrained=True,
            seed=26,
            cos_lr=(idx==1)
        )

if __name__ == "__main__":
    main()
