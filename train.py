import argparse
import warnings, os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"                 # 代表用cpu训练 不推荐！没意义！ 而且有些模块不能在cpu上跑
# os.environ["CUDA_VISIBLE_DEVICES"]="0"                  # 代表用第一张卡进行训练  0：第一张卡 1：第二张卡
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train YOLOv5 on the num1to6 dataset')
    parser.add_argument('--model', default='ultralytics/cfg/models/v5/yolov5.yaml')
    parser.add_argument('--data', default='../num1to6dataset/data.yaml')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--fliplr', type=float, default=0.5)
    parser.add_argument('--close_mosaic', type=int, default=0)
    parser.add_argument('--device', default='0')
    parser.add_argument('--project', default='runs/train')
    parser.add_argument('--name', default='YOLOv5')
    parser.add_argument('--exist_ok', action='store_true')
    args = parser.parse_args()

    model = YOLO(args.model)
    # model.load(' ') # loading pretrain weights
    model.train(data=args.data,                                     # 数据集配置文件：里面定义了 train/val 路径和类别 names
                cache=False,                              # 是否缓存数据： True：首次加载后放内存，加速训练但占用内存大 ; False：每个 epoch 都从硬盘重新读
                imgsz=args.imgsz,                         # 训练时输入图片的尺寸（长宽），越大越精细，但显存压力越大
                epochs=args.epochs,                       # 训练轮数
                batch=args.batch,                         # 每次迭代喂给网络的图片数量
                close_mosaic=args.close_mosaic,           # 在最后 N 个 epoch 关闭 mosaic 增强；close_mosaic=0表示一直使用mosaic
                workers=args.workers,                     # DataLoader 线程数，负责读图 & 增强；Linux 系统下一般 4~8 比较合适； Windows 系统下如果出现莫名卡死、无输出，可以尝试改成 0
                optimizer='SGD',                          # 优化器 SGD
                fliplr=args.fliplr,                       # 水平翻转概率；数字图像翻转后语义会改变，改进实验将其关闭
                device=args.device,                       # 指定显卡和多卡训练
                # resume=True,                            # 断点续训： True表示自动从上一次的 last.pt 接着训练
                # amp=False,                              # 混合精度训练：True（默认）表示用 FP16，加速训练并省显存
                project=args.project,                     # 结果保存的根目录
                name=args.name,                           # 本次实验的子目录名
                exist_ok=args.exist_ok,
                )
