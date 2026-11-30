# import numpy as np, h5py
# import os
# import SimpleITK as sitk
# import torch
# from scipy.ndimage import zoom
# import torch.nn.functional as F
# import cv2
# from natsort import natsorted
# import glob


# def CreateDatasetSynthesis(phase,input_path,contrast1='paraffin',contrast2='frozen'):
#     dir1=os.path.join(input_path,phase,contrast1)
#     dir2=os.path.join(input_path,phase,contrast2)
#     paths1=get_image_paths(dir1)
#     paths2=get_image_paths(dir2)
#     print(f"{contrast1}:{len(paths1)}, "f"{contrast2}:{len(paths2)}")
#     if len(paths1)!=len(paths2):
#         raise ValueError("两个数据集数量不一致")
#     data1=[]
#     data2=[]
#     for p1,p2 in zip(paths1,paths2):

#         img1=LoadDataSet(p1)
#         img2=LoadDataSet(p2)

#         data1.append(img1)
#         data2.append(img2)
#     data1=np.concatenate(data1,axis=0)
#     data2=np.concatenate(data2,axis=0)

#     dataset=torch.utils.data.TensorDataset(torch.from_numpy(data1),torch.from_numpy(data2))

#     return dataset

# #Dataset loading from load_dir and converintg to 256x256 
# def LoadDataSet(load_dir,padding=True,Norm=True):

#     data=read_image_file(load_dir)

#     # RGB
#     if data.ndim==3:

#         # H,W,C -> C,H,W
#         data=np.transpose(
#             data,
#             (2,0,1)
#         )

#     # 灰度兼容
#     elif data.ndim==2:

#         data=np.expand_dims(
#             data,
#             0
#         )

#     else:
#         raise ValueError(data.shape)

#     # C,H,W -> 1,C,H,W
#     data=np.expand_dims(
#         data,
#         0
#     )
#     data=data.astype(np.float32)
#     if padding:

#         pad_x=(256-data.shape[2])//2
#         pad_y=(256-data.shape[3])//2
#         data=np.pad(
#             data,
#             (
#                 (0,0),
#                 (0,0),
#                 (pad_x,pad_x),
#                 (pad_y,pad_y)
#             )
#         )

#     if Norm:

#         data=data/255.0

#         data=(data-0.5)/0.5

#     return data

# def get_image_paths(folder):

#     files=[]

#     for ext in ["*.jpg","*.jpeg","*.png","*.tif","*.tiff"]:
#         files+=glob.glob(
#             os.path.join(folder,ext)
#         )

#     if len(files)==0:
#         raise RuntimeError(f"{folder}没有图片")

#     return natsorted(files)

# def read_image_file(load_dir):
#     ext=os.path.splitext(load_dir)[-1].lower()

#     if ext in [".jpg",".jpeg",".png",".bmp",".tif",".tiff"]:

#         data=cv2.imread(load_dir,cv2.IMREAD_COLOR)

#         if data is None:
#             raise RuntimeError(f"读取失败:{load_dir}")

#         # BGR -> RGB
#         data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)

#     elif load_dir.endswith(".nii.gz"):

#         img=sitk.ReadImage(load_dir)
#         data=sitk.GetArrayFromImage(img)

#     else:
#         raise ValueError(f"不支持:{load_dir}")

#     return data


# 随机采样
import numpy as np, h5py
import os
import SimpleITK as sitk
import torch
from scipy.ndimage import zoom
import torch.nn.functional as F
import cv2
from natsort import natsorted
import glob

class UnpairedDataset(torch.utils.data.Dataset):

    def __init__(self,phase,input_path,contrast1='paraffin',contrast2='frozen'):

        dir1=os.path.join(input_path,phase,contrast1)
        dir2=os.path.join(input_path,phase,contrast2)

        self.paths1=get_image_paths(dir1)
        self.paths2=get_image_paths(dir2)

        print(f"{contrast1}:{len(self.paths1)}, {contrast2}:{len(self.paths2)}")


    def __len__(self):
        return max(len(self.paths1),len(self.paths2))


    def __getitem__(self,index):
        p1=self.paths1[index%len(self.paths1)]
        p2=self.paths2[np.random.randint(len(self.paths2))]

        img1=torch.from_numpy(LoadDataSet(p1)).float()
        img2=torch.from_numpy(LoadDataSet(p2)).float()

        name1=os.path.splitext(os.path.basename(p1))[0]
        name2=os.path.splitext(os.path.basename(p2))[0]

        return img1,img2,name1,name2


def CreateDatasetSynthesis(phase,input_path,contrast1='paraffin',contrast2='frozen'):

    return UnpairedDataset(
        phase,
        input_path,
        contrast1,
        contrast2
    )

#Dataset loading from load_dir and converintg to 256x256 
def LoadDataSet(load_dir,padding=False,Norm=True):

    data=read_image_file(load_dir)

    # H,W,C -> C,H,W
    if data.ndim==3:
        data=np.transpose(data,(2,0,1))

    # H,W -> 1,H,W
    elif data.ndim==2:
        data=np.expand_dims(data,0)

    else:
        raise ValueError(data.shape)

    data=data.astype(np.float32)


    if padding:

        pad_x=(256-data.shape[1])//2
        pad_y=(256-data.shape[2])//2

        data=np.pad(
            data,
            (
                (0,0),
                (pad_x,pad_x),
                (pad_y,pad_y)
            )
        )


    if Norm:

        data=data/255.0
        data=(data-0.5)/0.5


    return data

def get_image_paths(folder):

    files=[]

    for ext in ["*.jpg","*.jpeg","*.png","*.tif","*.tiff"]:
        files+=glob.glob(
            os.path.join(folder,ext)
        )

    if len(files)==0:
        raise RuntimeError(f"{folder}没有图片")

    return natsorted(files)

def read_image_file(load_dir):
    ext=os.path.splitext(load_dir)[-1].lower()

    if ext in [".jpg",".jpeg",".png",".bmp",".tif",".tiff"]:

        data=cv2.imread(load_dir,cv2.IMREAD_COLOR)

        if data is None:
            raise RuntimeError(f"读取失败:{load_dir}")

        # BGR -> RGB
        data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)

    elif load_dir.endswith(".nii.gz"):

        img=sitk.ReadImage(load_dir)
        data=sitk.GetArrayFromImage(img)

    else:
        raise ValueError(f"不支持:{load_dir}")

    return data
