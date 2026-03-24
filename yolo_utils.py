import numpy as np
import os, re, random, shutil
from pathlib import Path
import matplotlib.pyplot as plt
import SimpleITK as sitk

from PIL import Image, ImageDraw, ImageFont

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import matplotlib.cm as cm
import pydicom
# from pydicom.uid import generate_uid

def save_video_segments_as_nifti(video_segments, output_path, target_size=704, image_shape=(512, 512)):
    """
    video_segments에서 클래스별 마스크와 병합 마스크를 3D NIfTI로 저장

    Parameters:
        video_segments: dict[int, dict[int, np.ndarray]]
                        각 마스크 shape: (1, H, W)
        output_path: 저장 폴더 경로
        image_shape: 마스크의 (H, W) 크기 (default: 512x512)
    """
    os.makedirs(output_path, exist_ok=True)

    num_frames = max(video_segments.keys()) + 1
    num_classes = 4  # 클래스 0~3

    # 클래스별 마스크 스택 초기화
    class_volumes = {
        class_id: np.zeros((num_frames, *image_shape), dtype=np.uint8)
        for class_id in range(num_classes)
    }

    # 병합 마스크 스택 초기화
    merged_volume = np.zeros((num_frames, *image_shape), dtype=np.uint8)

    for frame_idx in range(num_frames):
        if frame_idx not in video_segments:
            continue

        for class_id, mask in video_segments[frame_idx].items():
            # mask shape: (1, H, W) → squeeze or select channel 0
            mask_2d = mask[0] if mask.ndim == 3 else mask
            class_volumes[class_id][frame_idx] = mask_2d
            merged_volume[frame_idx] |= mask_2d  # 논리합 병합

    # 저장 (클래스별)
    for class_id, volume in class_volumes.items():
        sitk_img = sitk.GetImageFromArray(volume)  # Z, Y, X
        out_path = os.path.join(output_path, f"class_{class_id}.nii.gz")
        sitk.WriteImage(sitk_img, out_path)
        print(f"✅ Class {class_id} saved to: {out_path}")

    # 저장 (병합)
    mask_image = sitk.GetImageFromArray(merged_volume)  # (z, y, x)
    original_size = mask_image.GetSize()
    original_spacing = mask_image.GetSpacing()    # 실제 spacing 정보

    # 2. 새로운 spacing 계산 (픽셀 개수 기준 보정)
    target_h, target_w = (target_size, target_size)
    new_size = [target_w, target_h, original_size[2]]  # (x, y, z)

    # 3. spacing 재계산 (z는 그대로 유지)
    new_spacing = [
        original_spacing[0] * original_size[0] / new_size[0],  # x spacing
        original_spacing[1] * original_size[1] / new_size[1],  # y spacing
        original_spacing[2]                                    # z spacing (unchanged)
    ]

    # 3. 리사이즈 설정
    resample = sitk.ResampleImageFilter()
    resample.SetSize(list(new_size))
    resample.SetOutputSpacing(new_spacing)
    resample.SetOutputOrigin(mask_image.GetOrigin())
    resample.SetOutputDirection(mask_image.GetDirection())
    # resample.SetInterpolator(sitk.sitkNearestNeighbor)
    resample.SetInterpolator(sitk.sitkLinear)

    resized_mask = resample.Execute(mask_image)
    binary_mask = sitk.BinaryThreshold(resized_mask, lowerThreshold=0.5, upperThreshold=1, insideValue=1, outsideValue=0)
    binary_mask = sitk.Cast(binary_mask, sitk.sitkUInt8)
    merged_path = os.path.join(output_path, "merged.nii.gz")
    sitk.WriteImage(binary_mask, merged_path)
    print(f"✅ Merged volume saved to: {merged_path}")

def overlay_nifti_mask_on_dicoms(dicom_folder, nifti_mask_path, output_folder, alpha=0.5, mask_intensity=1000):
    """
    NIfTI 마스크를 DICOM 픽셀 데이터에 덮어씌우되 메타데이터는 변경하지 않고 그대로 저장

    Parameters:
        dicom_folder (str): 원본 DICOM 시리즈 폴더
        nifti_mask_path (str): NIfTI 마스크 파일 경로
        output_folder (str): 결과 DICOM 저장 폴더
        alpha (float): 마스크 영역 밝기 가중치
        mask_intensity (int): 마스크 밝기 값
    """
    os.makedirs(output_folder, exist_ok=True)

    # 1. DICOM 파일 리스트
    dicom_files = sorted([os.path.join(dicom_folder, f) for f in os.listdir(dicom_folder) if f.endswith(".dcm")])
    num_slices = len(dicom_files)

    # 2. Load NIfTI mask (z, y, x)
    mask_img = sitk.ReadImage(nifti_mask_path)
    mask_arr = sitk.GetArrayFromImage(mask_img).astype(np.int16)
    # z축 flip
    mask = mask_arr[::-1]

    if mask.shape[0] != num_slices:
        raise ValueError(f"마스크 슬라이스 수 ({mask.shape[0]}) ≠ DICOM 개수 ({num_slices})")

    # 3. Overlay per slice
    for i, dcm_path in enumerate(dicom_files):
        ds = pydicom.dcmread(dcm_path)
        image = ds.pixel_array.astype(np.int16)
        mask_slice = mask[i]

        # Overlay: 픽셀 값만 수정
        image[mask_slice > 0] = ((1 - alpha) * image[mask_slice > 0] + alpha * mask_intensity).astype(np.int16)

        # 업데이트 및 저장
        ds.PixelData = image.tobytes()
        ds.save_as(os.path.join(output_folder, os.path.basename(dcm_path)))

    print(f"✅ {output_folder}에 {num_slices}장 저장 완료.")

def overlay_nifti_mask_on_2d_dicoms(dicom_folder, nifti_mask_path, output_folder, alpha=0.5, mask_intensity=1000):
    """
    3D NIfTI 마스크를 2D DICOM 이미지들에 overlay하고 저장

    Parameters:
        dicom_folder (str): 원본 DICOM 시리즈 폴더 (2D 파일들)
        nifti_mask_path (str): NIfTI 마스크 파일 경로 (3D)
        output_folder (str): 결과 DICOM 저장 폴더
        alpha (float): 마스크 overlay 밝기 비율 (0~1)
    """
    os.makedirs(output_folder, exist_ok=True)

    # 1. Load 2D DICOM 이미지들 (리스트)
    dicom_filenames = sorted([os.path.join(dicom_folder, f) for f in os.listdir(dicom_folder) if f.endswith(".dcm")])
    num_slices = len(dicom_filenames)
    
    # 2. Load NIfTI 마스크 (3D → Z, H, W)
    mask_img = sitk.ReadImage(nifti_mask_path)
    mask_arr = sitk.GetArrayFromImage(mask_img).astype(np.int16)
    # z축 flip
    mask_arr = mask_arr[::-1]

    if mask_arr.shape[0] != num_slices:
        raise ValueError(f"마스크 슬라이스 수 ({mask_arr.shape[0]}) ≠ DICOM 개수 ({num_slices})")

    # 3. 각 DICOM에 대해 overlay 생성
    for i, dicom_path in enumerate(dicom_filenames):
        dicom_img = sitk.ReadImage(dicom_path)
        dicom_arr = sitk.GetArrayFromImage(dicom_img).astype(np.int16)

        # 마스크 overlay
        overlay_arr = dicom_arr[0].copy()
        overlay_arr[mask_arr[i] > 0] = (1 - alpha) * overlay_arr[mask_arr[i] > 0] + alpha * mask_intensity
        
        # 다시 SimpleITK 이미지로 변환
        overlay = overlay_arr.reshape((1, *overlay_arr.shape))
        overlay_img = sitk.GetImageFromArray(overlay)
        overlay_img.CopyInformation(dicom_img)  # 메타데이터 복사

        # StudyInstanceUID와 SeriesInstanceUID는 첫 DICOM에서 가져와 고정
        study_uid = dicom_img.GetMetaData("0020|000d")
        series_uid = dicom_img.GetMetaData("0020|000e")
        sop_instance = dicom_img.GetMetaData("0008|0018")

        # 필수 메타데이터 설정
        # overlay_img.SetMetaData("0008|0018", generate_uid()) 
        overlay_img.SetMetaData("0008|0018", sop_instance)       # SOPInstanceUID (고유 ID)
        overlay_img.SetMetaData("0020|0013", str(i))                  # InstanceNumber
        overlay_img.SetMetaData("0020|000d", study_uid)               # StudyInstanceUID
        overlay_img.SetMetaData("0020|000e", series_uid)              # SeriesInstanceUID

        # 위치 정보 (Z축 위치 설정)
        # pos = list(map(float, dicom_img.GetMetaData("0020|0032").split('\\')))
        # spacing = float(dicom_img.GetSpacing()[2]) if dicom_img.GetDimension() == 3 else 1.0
        # pos[2] = (num_slices - 1 - i) * 0.5
        # overlay_img.SetMetaData("0020|0032", '\\'.join([f"{v:.4f}" for v in pos]))

        # 나머지 메타데이터 복사
        skip_keys = {"0008|0080", "0008|0090", "0010|0010"}  # 한글 포함 예상 태그

        for key in dicom_img.GetMetaDataKeys():
            if key in skip_keys or overlay_img.HasMetaDataKey(key):
                continue            
            overlay_img.SetMetaData(key, dicom_img.GetMetaData(key))
        
        # 저장
        output_path = os.path.join(output_folder, f"{i:04d}.dcm")
        sitk.WriteImage(overlay_img, output_path)        

        # 2. pydicom으로 다시 열어서 확실히 태그 수정
        # ds = pydicom.dcmread(output_path)

        # ds.StudyInstanceUID = study_uid
        # ds.SeriesInstanceUID = series_uid
        # ds.InstanceNumber = i
        # ds.ImagePositionPatient = [0.0, 0.0, dicom_img.GetOrigin()[2]]
        # print(dicom_img.GetOrigin()[2])

        # ds.save_as(output_path)

def save_masks_as_nifti(results, model_sam, output_path):
    """
    YOLO + SAM 연동 결과에서 모든 마스크를 3D로 쌓아서 NIfTI 파일로 저장

    Parameters:
        results: YOLO 결과 리스트
        model_sam: SAM 모델 (image_path, bboxes → SAM 결과)
        output_path: 저장할 NIfTI 경로
    """
    mask_stack = []

    for i in range(len(results)):
        if len(results[i]) == 0:
            mask_stack.append(np.zeros((512, 512), dtype=np.uint8))  # 비어있을 경우 0
            continue

        # SAM 실행
        results_sam = model_sam(results[i].path, bboxes=results[i].boxes.xyxy.cpu())
        masks = results_sam[0].masks.data.cpu().numpy()  # shape: (N, H, W)

        # 여러 마스크 병합 → 하나의 2D 마스크
        merged_mask = np.any(masks, axis=0).astype(np.uint8)  # shape: (H, W)
        mask_stack.append(merged_mask)

    # 3D 스택 (Z, H, W)
    mask_volume = np.flip(np.stack(mask_stack, axis=0), axis=0)

    # NIfTI로 저장
    nifti_img = nib.Nifti1Image(mask_volume, affine=np.eye(4))
    nib.save(nifti_img, output_path)
    print(f"✅ NIfTI saved to: {output_path}")
    return mask_volume

class YOLOv8_2_SAMVisualizer:
    def __init__(self, model_sam, grid_size=(4, 5), class_names=None):
        """
        YOLOv8 + SAM 결과 시각화기 초기화
        - model_sam: SAM 모델 (path, bboxes → SAM 결과)
        - grid_size: (rows, cols), 예: (4, 5) → 20장씩
        - class_names: {int: str} 형태의 클래스 이름 dict
        """
        if class_names is None:
            class_names = {
                0: "sacrum",
                1: "Rt ilium",
                2: "Lt ilium",
                3: "L Spine"
            }
        self.class_names = class_names
        self.model_sam = model_sam
        self.grid_size = grid_size
        self.cmap = cm.get_cmap("tab10")
        self.image_buffer = []
        self.bbox_buffer = []
        self.path_buffer = []
        self.counter = 0  # 전체 슬라이스 인덱싱
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=25)

    def add(self, result_yolo):
        """
        YOLO 단일 결과를 추가
        result_yolo: YOLO 단일 결과 객체 (필드: .path, .orig_img, .boxes.xyxy)
        """
        self.image_buffer.append(result_yolo.orig_img)
        self.bbox_buffer.append(result_yolo.boxes.data.cpu())
        self.path_buffer.append(result_yolo.path)
        self.counter += 1

        if len(self.image_buffer) == self.grid_size[0] * self.grid_size[1]:
            self._visualize_batch()

    def finalize(self):
        """남은 이미지 시각화"""
        if self.image_buffer:
            self._visualize_batch()

    def _visualize_batch(self):
        rows, cols = self.grid_size
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = axes.flatten()

        for i in range(len(self.image_buffer)):
            orig_img = np.array(self.image_buffer[i]).astype(np.float32)
            bboxes = self.bbox_buffer[i]
            path = self.path_buffer[i]

            # ✅ bboxes 없을 경우 스킵
            if bboxes is None or len(bboxes) == 0:
                img_pil = Image.fromarray(orig_img.astype(np.uint8))
                axes[i].imshow(img_pil)
                axes[i].axis("off")
                axes[i].set_title(os.path.basename(path))
                continue

            # SAM 실행
            results_sam = self.model_sam(orig_img, bboxes=bboxes[:,:4], verbose=False)
            masks = results_sam[0].masks.data.cpu().numpy()

            for k in range(masks.shape[0]):
                mask = masks[k].astype(bool)
                color = np.array(self.cmap(k % 10)[:3]) * 255
                orig_img[mask] = orig_img[mask] * 0.5 + color * 0.5

            # 바운딩 박스 그리기
            img_pil = Image.fromarray(orig_img.astype(np.uint8))
            draw = ImageDraw.Draw(img_pil)
            for bbox in bboxes:
                x1, y1, x2, y2, conf, cls_id = bbox.tolist()
                cls_name = self.class_names.get(int(cls_id), f"class_{int(cls_id)}")
                draw.rectangle([x1, y1, x2, y2], outline="green", width=2)
                draw.text((x1, max(y1 - 10, 0)), cls_name, fill="red", font=self.font)

            axes[i].imshow(img_pil)
            axes[i].axis("off")
            axes[i].set_title(os.path.basename(path))

        for j in range(len(self.image_buffer), len(axes)):
            axes[j].axis('off')

        plt.tight_layout()
        plt.show()

        self.image_buffer.clear()
        self.bbox_buffer.clear()
        self.path_buffer.clear()

# dicom to png
def series_load(path, output_size=None):
    """
    DICOM 시리즈를 로드하고, x/y 크기를 output_size로 리사이즈 (z는 유지)
    """
    reader = sitk.ImageSeriesReader()
    reader.LoadPrivateTagsOn()
    reader.MetaDataDictionaryArrayUpdateOn()

    dicoms = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(path)
    reader.SetFileNames(dicoms)
    image3D = reader.Execute()

    if output_size is not None:
        original_size = image3D.GetSize()       # (x, y, z)
        original_spacing = image3D.GetSpacing()

        new_size = [output_size, output_size, original_size[2]]
        new_spacing = [
            original_spacing[0] * (original_size[0] / new_size[0]),
            original_spacing[1] * (original_size[1] / new_size[1]),
            original_spacing[2]
        ]

        resample = sitk.ResampleImageFilter()
        resample.SetSize(new_size)
        resample.SetOutputSpacing(new_spacing)
        resample.SetOutputOrigin(image3D.GetOrigin())
        resample.SetOutputDirection(image3D.GetDirection())
        resample.SetInterpolator(sitk.sitkLinear)

        image3D = resample.Execute(image3D)

    return image3D


def normalize(data):
    """
    numpy array를 0~1로 정규화
    """
    min_val = np.min(data)
    max_val = np.max(data)
    return (data - min_val) / (max_val - min_val)


def save_slices_as_png(image3D, save_dir, prefix_name="Slice"):
    """
    SimpleITK 3D 이미지 → PNG로 슬라이스 저장
    """
    os.makedirs(save_dir, exist_ok=True)
    array3d = sitk.GetArrayFromImage(image3D)  # shape: (z, y, x)

    for z in range(array3d.shape[0]):
        slice_2d = array3d[z]
        slice_2d = (255 * normalize(slice_2d)).astype(np.uint8)
        pil_img = Image.fromarray(slice_2d)
        pil_img.save(os.path.join(save_dir, f"{prefix_name}_{z:04d}.png"))

    print(f"✅ {array3d.shape[0]}개의 슬라이스가 저장되었습니다 → {save_dir}")

# data random Split
## train dataset ratio로 나누고, empty label 생성
def split_yolo_dataset(base_dir, val_ratio=0.05, test_ratio=0.02, seed=26, img_ext=".png"):
    """
    YOLO 형식 데이터셋을 train/val/test로 분할하는 함수

    Parameters:
        base_dir (str or Path): 'images/train' 및 'labels/train' 이 포함된 기본 경로
        val_ratio (float): validation 데이터 비율 (ex: 0.05)
        test_ratio (float): test 데이터 비율 (ex: 0.02)
        seed (int): 랜덤 시드
        img_ext (str): 이미지 확장자 (ex: '.png', '.jpg')

    동작:
        images/train 및 labels/train 기준으로 데이터를 불러와
        images/val, images/test, labels/val, labels/test로 자동 분할 및 이동
    """
    base_dir = Path(base_dir)
    img_dir = base_dir / "images/train"
    label_dir = base_dir / "labels/train"

    splits = ["train", "val", "test"]

    for split in splits:
        (base_dir / f"images/{split}").mkdir(parents=True, exist_ok=True)
        (base_dir / f"labels/{split}").mkdir(parents=True, exist_ok=True)

    img_files = sorted(list(img_dir.glob(f"*{img_ext}")))
    random.seed(seed)
    random.shuffle(img_files)

    n_total = len(img_files)
    n_val = int(n_total * val_ratio)
    n_test = int(n_total * test_ratio)

    val_files = img_files[:n_val]
    test_files = img_files[n_val:n_val + n_test]
    train_files = img_files[n_val + n_test:]

    def move_files(files, split):
        for img_file in files:
            label_file = label_dir / (img_file.stem + ".txt")
            target_img = base_dir / f"images/{split}" / img_file.name
            target_lbl = base_dir / f"labels/{split}" / label_file.name

            shutil.move(str(img_file), target_img)

            if label_file.exists():
                shutil.move(str(label_file), target_lbl)
            else:
                target_lbl.touch()

    move_files(train_files, "train")
    move_files(val_files, "val")
    move_files(test_files, "test")

    print(f"✅ Split 완료: 총 {n_total}개 → train {len(train_files)}, val {len(val_files)}, test {len(test_files)}")


# nifti 2 bbox
def extract_yolo_labels(mask_2d, class_id=0):
    labels = []
    objects = np.unique(mask_2d)
    if 0 in objects:
        objects = objects[objects != 0]  # 배경 제외

    for obj in objects:
        coords = np.argwhere(mask_2d == obj)
        if coords.size == 0:
            continue
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        x_center = ((x_min + x_max) / 2) / mask_2d.shape[1]
        y_center = ((y_min + y_max) / 2) / mask_2d.shape[0]
        width = (x_max - x_min) / mask_2d.shape[1]
        height = (y_max - y_min) / mask_2d.shape[0]

        labels.append(f"{obj-1} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    return labels

def convert_nifti_to_yolo(img_path, label_path, output_dir='/home/wbct/Workspace/dataset/Pelvic_yolo'):
    """
    img_path에는 .nii.gz
    label_path에도 .nii.gz
    """
    output_dir = Path(output_dir)
    img_nii = nib.load(img_path)
    label_nii = nib.load(label_path)

    img_data = img_nii.get_fdata()
    label_data = label_nii.get_fdata()

    output_images = output_dir / "images" / "train"
    output_labels = output_dir / "labels" / "train"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    output_case = Path(img_path).parent.name
    number = Path(img_path)
    output_number = re.search(r'\d+', number.stem).group()

    rand_number = np.random.randint(20, img_data.shape[2])

    plt.figure(figsize=(10,6))
    plt.subplot(121)
    plt.imshow(np.rot90(img_data[:,:,rand_number], -1), 'gray')
    plt.subplot(122)
    plt.imshow(np.rot90(label_data[:,:,rand_number], -1))
    plt.show()

    for i in range(img_data.shape[2]):  # slice-by-slice
        img_slice = img_data[:, :, i]
        label_slice = label_data[:, :, i]
        
        # ✅ 회전 보정 (오른쪽으로 90도)
        img_slice = np.rot90(img_slice, k=-1)
        label_slice = np.rot90(label_slice, k=-1)
        
        # normalize image and save
        img_norm = ((img_slice - np.min(img_slice)) / (np.max(img_slice) - np.min(img_slice)) * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_norm)
        img_filename = f"{output_case}_{output_number}_{i:03}.png"
        img_pil.save(output_images / img_filename)

        # extract label
        labels = extract_yolo_labels(label_slice.astype(np.uint8))
        with open(output_labels / f"{output_case}_{output_number}_{i:03}.txt", "w") as f:
            if labels:
                f.write("\n".join(labels))

    print("✅ ", output_case, output_number, " NIfTI 변환 완료!")



def visualize_sam_masks_on_image(results, model_sam, max_samples=40):
    """
    YOLO 결과와 SAM 모델을 이용해 마스크를 색상 오버레이하여 시각화

    Parameters:
        results: YOLO 결과 리스트
        model_sam: SAM 모델 객체 (path, bboxes → 결과)
        max_samples: 최대 시각화할 결과 수
    """
    cmap = plt.get_cmap("tab10")

    for j in range(min(max_samples, len(results))):
        if len(results[j]) == 0:
            continue

        # SAM 실행
        results_sam = model_sam(results[j].path, bboxes=results[j].boxes.xyxy.cpu())
        masks = results_sam[0].masks.data.cpu().numpy()  # (N, H, W)

        # 원본 이미지 준비
        copy = np.array(results[j].orig_img).copy().astype(np.float32)

        for k in range(masks.shape[0]):
            mask = masks[k].astype(bool)

            # 고유 색상 생성 (RGB)
            color = np.array(cmap(k % 10)[:3]) * 255  # 0~1 → 0~255
            color = color.astype(np.float32)

            # 마스크 영역에 색상 혼합 (50% 투명도)
            copy[mask] = copy[mask] * 0.5 + color * 0.5

        # 시각화
        blended_img = Image.fromarray(copy.astype(np.uint8))
        plt.figure(figsize=(6, 6))
        plt.imshow(blended_img)
        plt.title(results[j].path)
        plt.axis("off")
        plt.show()

class YOLOv8Visualizer:
    def __init__(self, class_names, grid_size=(4, 5), conf_threshold=0.25):
        """
        YOLOv8 결과 시각화기 초기화
        - class_names: {int: str} 형태의 클래스 이름 dict
        - grid_size: (rows, cols), 예: (4, 5) → 20장씩
        - conf_threshold: confidence 임계값
        """
        self.class_names = class_names
        self.grid_size = grid_size
        # self.conf_threshold = conf_threshold
        self.image_buffer = []
        self.bbox_buffer = []
        self.title_buffer = []
        self.counter = 0  # 전체 슬라이스 인덱싱

    def add(self, image_np, bbox_tensor, title=None):
        """
        단일 이미지와 bbox tensor ([N, 6]: x1, y1, x2, y2, conf, class_id)를 추가
        20장이 차면 자동으로 grid 시각화
        """
        self.image_buffer.append(image_np)
        self.bbox_buffer.append(bbox_tensor)
        self.title_buffer.append(title)
        self.counter += 1

        if len(self.image_buffer) == self.grid_size[0] * self.grid_size[1]:
            self._visualize_batch()

    def finalize(self):
        """
        마지막 남은 이미지들 시각화 (20장 미만)
        """
        if self.image_buffer:
            self._visualize_batch()

    def _visualize_batch(self):
        """
        20장의 이미지와 bbox를 grid 형태로 시각화
        """
        rows, cols = self.grid_size
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = axes.flatten()

        for i in range(len(self.image_buffer)):
            img_np = self.image_buffer[i]
            bboxes = self.bbox_buffer[i]
            title = self.title_buffer[i] or f"Slice {self.counter - len(self.image_buffer) + i}"

            img = Image.fromarray(img_np.astype('uint8'), 'RGB')
            draw = ImageDraw.Draw(img)

            for bbox in bboxes:
                x1, y1, x2, y2, conf, cls_id = bbox.tolist()
                # if conf < self.conf_threshold:
                    # continue
                cls_name = self.class_names.get(int(cls_id), f"class_{int(cls_id)}")
                draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
                draw.text((x1, max(y1 - 10, 0)), f"{cls_name} {conf:.2f}", fill="red")

            axes[i].imshow(img)
            axes[i].axis('off')
            axes[i].set_title(title)

        for j in range(len(self.image_buffer), len(axes)):
            axes[j].axis('off')

        plt.tight_layout()
        plt.show()

        self.image_buffer = []
        self.bbox_buffer = []
