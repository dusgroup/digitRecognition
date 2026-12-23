import warnings
warnings.filterwarnings('ignore')
import argparse
from ultralytics import YOLO


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run inference / detection')
    parser.add_argument('--weights', default='runs/train/YOLOv5/improved/weights/best.pt')
    parser.add_argument('--source', default='../num1to6dataset/images/test')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--name', default='detect')
    parser.add_argument('--device', default='0')
    parser.add_argument('--save_txt', action='store_true')
    args = parser.parse_args()
    model = YOLO(args.weights)                                  # 训练得出的权重文件路径
    model.predict(source=args.source,                           # 推理检测数据集路径
                  imgsz=args.imgsz,                             # 推理时的输入尺寸，需与训练时大致一致
                  conf=args.conf,
                  device=args.device,
                  project='runs/detect',                        # 推理结果保存的根目录
                  name=args.name,                               # 本次推理的子目录名
                  save=True,                                    # 是否保存带检测框的结果图片/视频
                  save_txt=args.save_txt,                       # 是否保存 YOLO 格式的检测结果
                  # iou=0.7,                                    # NMS 的 IoU 阈值，用于去除重叠框
                  # agnostic_nms=True,                          # 类别无关的 NMS： True：不同类别之间也会互相抑制；False：每个类别单独做 NMS
                  # visualize=True,                             # 可视化特征图（feature maps）
                  # line_width=2,                               # 绘制检测框的线宽（像素），默认自适应图片大小
                  # show_conf=False,                            # 是否在图片上显示置信度数字：
                  # show_labels=False,                          # 是否显示类别标签文字
                  # save_txt=True,                              # 是否保存 txt 结果（YOLO 格式的标签文件）
                  # save_crop=True,                             # 是否保存检测到的目标裁剪图
                )
