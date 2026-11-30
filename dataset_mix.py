import os,glob,cv2,torch
import numpy as np
import SimpleITK as sitk
from natsort import natsorted

IMG_EXT=["*.jpg","*.jpeg","*.png","*.bmp","*.tif","*.tiff"]

# class UnpairedDataset(torch.utils.data.Dataset):
#     def __init__(self,phase,input_path,contrast1='paraffin',contrast2='frozen',samples_per_epoch=None):
#         self.dir1=os.path.join(input_path,phase,contrast1)
#         self.dir2=os.path.join(input_path,phase,contrast2)

#         self.patient1=get_patient_images(self.dir1)
#         self.patient2=get_patient_images(self.dir2)

#         self.paths1=[p for imgs in self.patient1.values() for p in imgs]
#         self.paths2=[p for imgs in self.patient2.values() for p in imgs]

#         self.patient_names1=list(self.patient1.keys())
#         self.patient_names2=list(self.patient2.keys())

#         self.samples_per_epoch=samples_per_epoch if samples_per_epoch is not None else max(len(self.paths1),len(self.paths2))

#         print(f"{contrast1}: {len(self.patient1)} patients, {len(self.paths1)} images")
#         print(f"{contrast2}: {len(self.patient2)} patients, {len(self.paths2)} images")
#         print(f"samples per epoch: {self.samples_per_epoch}")

#     def __len__(self):
#         return self.samples_per_epoch

#     def __getitem__(self,index):
#         patient_name=self.patient_names2[np.random.randint(len(self.patient_names2))]

#         if patient_name not in self.patient1:
#             raise RuntimeError(f"{patient_name} 在 paraffin 中不存在对应病人")

#         imgs1=self.patient1[patient_name]
#         imgs2=self.patient2[patient_name]

#         p1=imgs1[np.random.randint(len(imgs1))]
#         p2=imgs2[np.random.randint(len(imgs2))]

#         img1=torch.from_numpy(LoadDataSet(p1)).float()
#         img2=torch.from_numpy(LoadDataSet(p2)).float()

#         name1=os.path.splitext(os.path.basename(p1))[0]
#         name2=os.path.splitext(os.path.basename(p2))[0]

#         return img1,img2,name1,name2

class UnpairedDataset(torch.utils.data.Dataset):
    def __init__(self,phase,input_path,contrast1='paraffin',contrast2='frozen',samples_per_epoch=None):
        self.dir1=os.path.join(input_path,phase,contrast1)
        self.dir2=os.path.join(input_path,phase,contrast2)

        self.patient1=get_patient_images(self.dir1)
        self.patient2=get_patient_images(self.dir2)

        self.paths1=[p for imgs in self.patient1.values() for p in imgs]
        self.paths2=[p for imgs in self.patient2.values() for p in imgs]

        self.patient_names1=list(self.patient1.keys())
        self.patient_names2=list(self.patient2.keys())

        # 默认每个epoch遍历一次全部frozen
        self.samples_per_epoch=samples_per_epoch if samples_per_epoch is not None else len(self.paths2)

        print(f"{contrast1}: {len(self.patient1)} patients, {len(self.paths1)} images")
        print(f"{contrast2}: {len(self.patient2)} patients, {len(self.paths2)} images")
        print(f"samples per epoch: {self.samples_per_epoch}")

    def __len__(self):
        return self.samples_per_epoch

    # def __getitem__(self,index):
    #     # Frozen按index遍历，保证每张至少出现一次
    #     p2=self.paths2[index%len(self.paths2)]

    #     # 根据Frozen路径得到病人名
    #     patient_name=os.path.basename(os.path.dirname(p2))

    #     if patient_name not in self.patient1:
    #         raise RuntimeError(f"{patient_name} 在 paraffin 中不存在对应病人")

    #     # 同病人Paraffin随机取一张
    #     imgs1=self.patient1[patient_name]
    #     p1=imgs1[np.random.randint(len(imgs1))]

    #     img1=torch.from_numpy(LoadDataSet(p1)).float()
    #     img2=torch.from_numpy(LoadDataSet(p2)).float()

    #     name1=os.path.splitext(os.path.basename(p1))[0]
    #     name2=os.path.splitext(os.path.basename(p2))[0]

    #     return img1,img2,name1,name2

    def __getitem__(self, index):
        # 遍历 frozen；当 samples_per_epoch 大于图片数时循环取图
        p2 = self.paths2[index % len(self.paths2)]

        # 从所有 paraffin 图像中随机取一张，不要求文件名或病人对应
        p1 = self.paths1[np.random.randint(len(self.paths1))]

        img1 = torch.from_numpy(LoadDataSet(p1)).float()
        img2 = torch.from_numpy(LoadDataSet(p2)).float()

        name1 = os.path.splitext(os.path.basename(p1))[0]
        name2 = os.path.splitext(os.path.basename(p2))[0]

        return img1, img2, name1, name2

def CreateDatasetSynthesis(phase,input_path,contrast1='paraffin',contrast2='frozen',samples_per_epoch=None):
    return UnpairedDataset(phase,input_path,contrast1,contrast2,samples_per_epoch)

def get_patient_images(root):
    if not os.path.isdir(root):raise RuntimeError(f"文件夹不存在: {root}")

    patients={}
    for patient in natsorted(os.listdir(root)):
        patient_dir=os.path.join(root,patient)
        if not os.path.isdir(patient_dir):continue

        files=[]
        for ext in IMG_EXT:files+=glob.glob(os.path.join(patient_dir,ext))
        files=natsorted(files)

        if len(files)>0:patients[patient]=files

    if len(patients)==0:raise RuntimeError(f"{root} 下没有找到病人图像文件夹")
    return patients

def LoadDataSet(load_dir,padding=False,Norm=True):
    data=read_image_file(load_dir)

    if data.ndim==3:data=np.transpose(data,(2,0,1))
    elif data.ndim==2:data=np.expand_dims(data,0)
    else:raise ValueError(data.shape)

    data=data.astype(np.float32)

    if padding:
        h,w=data.shape[1:]
        pad_h=max(0,512-h)
        pad_w=max(0,512-w)
        top=pad_h//2
        bottom=pad_h-top
        left=pad_w//2
        right=pad_w-left
        data=np.pad(data,((0,0),(top,bottom),(left,right)))

    if Norm:
        data=data/255.0
        data=(data-0.5)/0.5

    return data

def read_image_file(load_dir):
    ext=os.path.splitext(load_dir)[-1].lower()

    if ext in [".jpg",".jpeg",".png",".bmp",".tif",".tiff"]:
        data=cv2.imread(load_dir,cv2.IMREAD_COLOR)
        if data is None:raise RuntimeError(f"读取失败: {load_dir}")
        data=cv2.cvtColor(data,cv2.COLOR_BGR2RGB)

    elif load_dir.lower().endswith(".nii.gz"):
        img=sitk.ReadImage(load_dir)
        data=sitk.GetArrayFromImage(img)

    else:
        raise ValueError(f"不支持: {load_dir}")

    return data